function collect_log(action, arg)
%COLLECT_LOG  Save out.raw_log of the flown model (Quad_Pay_SMC_Adaptive_TCN_V2) plus the physical parameters found in the base workspace.
%
%   Put   collect_log;   into the model callback  Model Properties > Callbacks > StopFcn.
%
%   Output (folder  matlab_simulink_log/<yyyyMMdd>/  next to the model file, one sub-folder per day):
%       <yyyyMMdd_HHmm>.csv   time series: clock_t ... mp_hat  +  true_mp, true_l, true_lx, true_ly (constant columns)
%       <yyyyMMdd_HHmm>.json  metadata + every physical parameter / gain that exists in the base workspace
%
%   raw_log layout = the 17-input Mux inside the LOG subsystem (47 columns):
%       clock | tcn_out(10) | body_pos(3) | body_vel(3) | body_acc(3) | body_att(3) | body_rate(3)
%             | pay_att(2) | pay_rate(2) | att_sp(3) | tau_raw(3) | u1_N | mp_hat
%             | ob_pos_sp(3) | tau_total(3) | tau_c(2) | gain
%   tau_raw (CSV: tau_x/y/z) is the SMC torque WITHOUT the TCN compensation (what the TCN gets as input);
%   tau_total is what was actually commanded (tau_raw + tau_c on roll/pitch); tau_c is the gated compensation.
%   Older layouts are still recognised by width: 38 columns (no pos_sp/tau_total/tau_c/gain) and 39 (+ px4_arm, dropped).
%
%   In StopFcn the variable 'out' may not exist yet (Simulink assigns it after the callback returns), so the save is
%   retried by a short timer. A failure here only prints a warning; it never stops or alters the simulation.
%
%   Optional time-base probe (separate file, the main CSV/JSON layout is NOT changed):
%       collect_log('time_start')      once, from the Command Window, BEFORE the first run (needs the bridge that
%                                      publishes /simulink/px4_time = [px4_t_s, wall_t_s]; ROS domain 0, or
%                                      collect_log('time_start', domain_id)).
%       collect_log                    in StopFcn as before: besides the main log it now also writes
%                                      <same stem>_time.csv  (ml_posix, px4_t, wall_t) and <same stem>_time.json,
%                                      holding every message received since the previous stop, then re-arms itself.
%       collect_log('time_stop')       shuts the probe down.
%   If the probe was never started, nothing changes except one console hint line.

    if nargin >= 1 && ischar(action)
        switch action
            case 'time_start'
                if nargin < 2, arg = 0; end
                time_probe_start(arg);
                return;
            case 'time_stop'
                time_probe_stop();
                return;
            otherwise
                warning('collect_log:action', 'Unknown action ''%s''; ignored.', action);
                return;
        end
    end

    cfg = struct('retry_period_s', 0.5, 'retry_max', 40);
    try
        if base_has('out')
            do_save();
        else
            t = timer('ExecutionMode', 'fixedSpacing', 'Period', cfg.retry_period_s, ...
                'TasksToExecute', cfg.retry_max, 'Name', 'collect_log_retry');
            t.TimerFcn = @(tm, ~) retry_tick(tm);
            t.StopFcn  = @(tm, ~) delete(tm);
            start(t);
        end
    catch ME
        warning('collect_log:failed', 'collect_log failed: %s', ME.message);
    end
end

% -------------------------------------------------------------------------
function retry_tick(tm)
    try
        if base_has('out')
            stop(tm);
            do_save();
        end
    catch ME
        stop(tm);
        warning('collect_log:failed', 'collect_log failed: %s', ME.message);
    end
end

function tf = base_has(name)
    tf = evalin('base', sprintf('exist(''%s'', ''var'') == 1', name));
end

% -------------------------------------------------------------------------
function do_save()
    out_obj = evalin('base', 'out');
    try
        if isa(out_obj, 'Simulink.SimulationOutput')
            raw = out_obj.get('raw_log');
        else
            raw = out_obj.raw_log;
        end
    catch
        warning('collect_log:noRawLog', 'out has no raw_log; nothing saved.');
        return;
    end

    [t_vec, D] = parse_log(raw);
    if isempty(D)
        warning('collect_log:empty', 'raw_log is empty; nothing saved.');
        return;
    end

    % Pick the column layout by width (current 47, legacy 38, legacy + px4_arm 39).
    names_cur = signal_names('current');
    names_old = signal_names('legacy');
    w = size(D, 2);
    if w == numel(names_cur)
        names = names_cur;
    elseif w == numel(names_old)
        names = names_old;
    elseif w == numel(names_old) + 1
        D = D(:, 1:end - 1);                       % px4_arm was the last Mux input in the oldest layout
        names = names_old;
    else
        warning('collect_log:width', ['raw_log has %d columns but %d (or %d) are expected; saving with generic names ' ...
            '(col_1..col_N). Update signal_names() if the Mux changed.'], w, numel(names_cur), numel(names_old));
        names = arrayfun(@(k) sprintf('col_%d', k), 1:w, 'UniformOutput', false);
    end

    % Physical parameters present in the base workspace
    [P, missing] = read_params();
    true_vals = [get_num(P, 'sdf_mp'), get_num(P, 'l'), get_num(P, 'sdf_lx'), get_num(P, 'sdf_ly')];
    true_cols = repmat(true_vals, size(D, 1), 1);

    T = array2table([t_vec(:), D, true_cols], ...
        'VariableNames', [{'time'}, names(:).', {'true_mp', 'true_l', 'true_lx', 'true_ly'}]);

    % Output folder next to the model file
    model_file = '';
    try
        model_file = get_param(bdroot, 'FileName');
    catch
    end
    if isempty(model_file)
        base_dir = pwd;
        model_name = 'unknown';
    else
        [base_dir, model_name] = fileparts(model_file);
    end
    stamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmm'));
    out_dir = fullfile(base_dir, 'matlab_simulink_log', stamp(1:8));    % one sub-folder per day: matlab_simulink_log/yyyyMMdd/
    if ~isfolder(out_dir)
        mkdir(out_dir);
    end

    stem = stamp;
    k = 1;
    while isfile(fullfile(out_dir, [stem '.csv']))      % two stops within one minute: never overwrite
        k = k + 1;
        stem = sprintf('%s_%d', stamp, k);
    end
    csv_path = fullfile(out_dir, [stem '.csv']);
    json_path = fullfile(out_dir, [stem '.json']);

    writetable(T, csv_path);

    meta = struct();
    meta.saved_at = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
    meta.model = model_name;
    meta.n_samples = size(D, 1);
    meta.t_start = t_vec(1);
    meta.t_end = t_vec(end);
    meta.log_sample_time_s = median(diff(t_vec));
    meta.columns = [{'time'}, names(:).', {'true_mp', 'true_l', 'true_lx', 'true_ly'}];
    meta.true_columns_source = 'true_mp=sdf_mp, true_l=l, true_lx=sdf_lx, true_ly=sdf_ly (workspace values at stop time)';
    meta.params = P;
    meta.params_missing = missing;
    fid = fopen(json_path, 'w');
    if fid > 0
        fwrite(fid, jsonencode(meta, 'PrettyPrint', true), 'char');
        fclose(fid);
    else
        warning('collect_log:json', 'Could not write %s', json_path);
    end

    fprintf('[collect_log] saved %d samples x %d columns -> %s (params: %s)\n', ...
        size(T, 1), size(T, 2), csv_path, json_path);

    try
        save_time_log(out_dir, stem, t_vec);           % optional side file; must never affect the main save
    catch ME_t
        warning('collect_log:timeLog', 'time log not saved: %s', ME_t.message);
    end
end

% -------------------------------------------------------------------------
% Time-base probe: subscribes to /simulink/px4_time while the model runs and writes <stem>_time.csv at stop.
function time_probe_start(domain_id)
    st = getappdata(0, 'collect_log_time');
    if ~isempty(st) && isstruct(st) && isfield(st, 'node') && isvalid(st.node)
        time_buf('reset');
        fprintf('[collect_log] time probe already running; buffer cleared.\n');
        return;
    end
    time_buf('reset');
    node = ros2node('collect_log_time', domain_id);
    sub = ros2subscriber(node, '/simulink/px4_time', 'std_msgs/Float64MultiArray', @time_cb, ...
        'Reliability', 'besteffort', 'Durability', 'volatile', 'History', 'keeplast', 'Depth', 20000);   % deep queue: keeps messages if MATLAB is busy simulating
    setappdata(0, 'collect_log_time', struct('node', node, 'sub', sub, 'domain', domain_id));
    fprintf('[collect_log] time probe started: /simulink/px4_time (ROS domain %d).\n', domain_id);
end

function time_probe_stop()
    st = getappdata(0, 'collect_log_time');
    if ~isempty(st)
        try
            delete(st.node);                           % also releases the subscriber
        catch
        end
        rmappdata(0, 'collect_log_time');
    end
    time_buf('reset');
    fprintf('[collect_log] time probe stopped.\n');
end

function time_cb(msg)
    time_buf('add', [(now - 719529) * 86400, double(msg.data(:)).']);   % MATLAB receipt time [s, local] + payload
end

function out = time_buf(op, row)
    persistent B n
    out = [];
    switch op
        case 'reset'
            B = [];
            n = 0;
        case 'add'
            if isempty(B)
                B = nan(4096, numel(row));
                n = 0;
            end
            w = size(B, 2);
            if numel(row) < w
                row(end + 1:w) = nan;
            end
            if n >= size(B, 1)
                B(end + size(B, 1), 1) = nan;          % double the capacity
            end
            n = n + 1;
            B(n, :) = row(1:w);
        case 'get'
            if isempty(B)
                out = zeros(0, 3);
            else
                out = B(1:n, :);
            end
    end
end

function save_time_log(out_dir, stem, t_vec)
    st = getappdata(0, 'collect_log_time');
    if isempty(st)
        fprintf('[collect_log] time probe not started (run collect_log(''time_start'') before the flight to record /simulink/px4_time).\n');
        return;
    end
    M = time_buf('get');
    stop_posix = (now - 719529) * 86400;
    time_buf('reset');                                 % re-armed: the subscriber stays alive for the next run
    if isempty(M)
        warning('collect_log:timeEmpty', ['time probe received no /simulink/px4_time message ' ...
            '(bridge not updated, topic not visible from MATLAB, or MATLAB callbacks blocked during the run).']);
        return;
    end
    names = [{'ml_posix', 'px4_t', 'wall_t'}, arrayfun(@(k) sprintf('px4_time_%d', k), 3:size(M, 2) - 1, 'UniformOutput', false)];
    names = names(1:size(M, 2));
    T = array2table(M, 'VariableNames', names);
    csv_path = fullfile(out_dir, [stem '_time.csv']);
    writetable(T, csv_path);

    meta = struct();
    meta.note = ['ml_posix = MATLAB receipt time of the message [s]; px4_t = PX4 clock [s]; wall_t = bridge host monotonic [s]. ' ...
        'Rows are every message since the previous stop (the run itself is the tail ending at ml_stop_posix).'];
    meta.main_log = [stem '.csv'];
    meta.sim_t_start = t_vec(1);
    meta.sim_t_end = t_vec(end);
    meta.ml_stop_posix = stop_posix;
    meta.n_rows = size(M, 1);
    meta.domain_id = st.domain;
    fid = fopen(fullfile(out_dir, [stem '_time.json']), 'w');
    if fid > 0
        fwrite(fid, jsonencode(meta, 'PrettyPrint', true), 'char');
        fclose(fid);
    end
    fprintf('[collect_log] saved %d time rows -> %s\n', size(M, 1), csv_path);
end

% -------------------------------------------------------------------------
function names = signal_names(layout)
    names = [ ...
        {'clock_t'}, ...
        {'tcn_t_in', 'tcn_tau_x', 'tcn_tau_y', 'tcn_alpha', 'tcn_beta', 'tcn_dalpha', 'tcn_dbeta', ...
         'tcn_a_N', 'tcn_a_E', 'tcn_valid'}, ...
        {'pos_x', 'pos_y', 'pos_z'}, ...
        {'vel_x', 'vel_y', 'vel_z'}, ...
        {'acc_x', 'acc_y', 'acc_z'}, ...
        {'att_roll', 'att_pitch', 'att_yaw'}, ...
        {'rate_p', 'rate_q', 'rate_r'}, ...
        {'pay_alpha', 'pay_beta'}, ...
        {'pay_dalpha', 'pay_dbeta'}, ...
        {'sp_roll', 'sp_pitch', 'sp_yaw'}, ...
        {'tau_x', 'tau_y', 'tau_z'}, ...
        {'u1N', 'mp_hat'}];
    if strcmp(layout, 'current')
        names = [names, ...
            {'pos_sp_x', 'pos_sp_y', 'pos_sp_z'}, ...
            {'tau_total_x', 'tau_total_y', 'tau_total_z'}, ...
            {'tau_c_x', 'tau_c_y'}, ...
            {'tcn_gain'}];
    end
end

function [t_vec, D] = parse_log(sig)
    if isa(sig, 'timeseries')
        t_vec = double(sig.Time(:));
        D = double(sig.Data);
    elseif isstruct(sig) && isfield(sig, 'signals')
        t_vec = double(sig.time(:));
        D = double(sig.signals.values);
    else
        t_vec = [];
        D = double(sig);
    end
    if ndims(D) == 3                                   % (1 x W x N) or (W x 1 x N) -> N x W
        D = reshape(permute(D, [3, 1, 2]), size(D, 3), []);
    elseif ~isempty(t_vec) && size(D, 1) ~= numel(t_vec) && size(D, 2) == numel(t_vec)
        D = D.';
    end
    if isempty(t_vec)
        t_vec = (0:size(D, 1) - 1).' / 125;
    end
end

function [P, missing] = read_params()
    wanted = { ...
        'mq', 'l', 'g', 'Ixx', 'Iyy', 'Izz', 'n_rotors', 'b_coef', 'w_max', 'w_min', 'mot_del', 'param', ...
        'F_max_rotor', 'T_max', 'norm_scale', 'tau_xy_max', 'tau_z_max', ...
        'rate_max_rol', 'rate_max_pit', 'rate_max_yaw', 'yaw_weight', ...
        'k_rol', 'lamda_rol', 'phi_rol', 'k_pit', 'lamda_pit', 'phi_pit', 'k_yaw', 'lamda_yaw', 'phi_yaw', ...
        'tau_rol_max_n', 'tau_pit_max_n', 'tau_yaw_max_n', 'att_param', ...
        'v_max_xy', 'v_max_z', 'a_max_xy', 'a_max_z', ...
        'k_x', 'lamda_x', 'phi_x', 'eta_x', 'k_y', 'lamda_y', 'phi_y', 'eta_y', ...
        'k_z', 'lamda_z', 'phi_z', 'eta_z', 'pos_param', ...
        'rls_cfg', 'mp_max', 'tilt_max', 'Ts', 'k_ts', ...
        'tcn_comp_enable', 'tcn_gain_max', 'tcn_ramp_up_s', 'tcn_ramp_down_s', 'tcn_tau_comp_max', 'tcn_stale_s', 'tcn_comp_cfg', ...
        'tcn_model_select', 'tcn_gain_start_xy', 'tcn_gain_end_xy', 'tcn_boost_lp_hz', ...
        'sdf_mp', 'sdf_lx', 'sdf_ly', 'sdf_lz_off', 'sdf_damping', 'sdf_friction'};
    P = struct();
    missing = {};
    for i = 1:numel(wanted)
        nm = wanted{i};
        if base_has(nm)
            v = evalin('base', nm);
            if isnumeric(v) || islogical(v)
                P.(nm) = double(v);
            end
        else
            missing{end + 1} = nm; %#ok<AGROW>
        end
    end
end

function v = get_num(P, name)
    if isfield(P, name) && isscalar(P.(name))
        v = P.(name);
    else
        v = NaN;
    end
end
