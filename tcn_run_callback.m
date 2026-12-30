function tcn_run_callback(stage, option)
%TCN_RUN_CALLBACK Start / stop the ROS 2 side of the TCN deployment from Simulink callbacks.
%
%   tcn_run_callback('init')    start_env : stop leftovers, then start in WSL (one process group):
%                                 1) MicroXRCEAgent udp4 -p 8888
%                                 2) ros_gz_bridge parameter_bridge (joint_state -> /joint_states)
%                                 3) ~/px4_matlab_bridge.py
%                                 4) ~/Tcn_px4_ws/<node file chosen by the workspace variable tcn_model_select of InitParam_v2.m:
%                                    1 tcn_node.py | 2 tcn_node_v2d.py | 3 tcn_node_v3.py | 4 gru_node_v1.py | 5 tcn_node_v2fast.py | 6 tcn_node_v3a.py | 7 tcn_node_v3afast.py | 8 tcn_node_v2fast.py (raw sp) | 9 tcn_node_v4.py | 10 tcn_node_v4sched.py; see get_env_config>
%                               and block until all four are alive (error + clean stop otherwise).
%   tcn_run_callback('init', 'gcs')   the same plus 5) ~/Tcn_px4_ws/gcs_gateway.py, the link to the ground-station app (Ground_Station/app_main.py);
%                               used by the InitFcn of Quad_Pay_SMC_Adaptive_TCN_GCS.slx only
%   tcn_run_callback('stop')    stop_env  : TERM the process group, wait, KILL what is left, verify clean.
%   tcn_run_callback('status')  print the matching processes and the tail of their logs.
%
%   Intended use (Model Properties > Callbacks):
%       InitFcn : ... existing lines ...;  tcn_run_callback('init');
%       StopFcn : collect_log(...);  tcn_run_callback('stop');     % keep it AFTER collect_log
%
%   PX4 SITL + Gazebo are NOT handled here: start them yourself in WSL
%       cd ~/PX4-Autopilot && make px4_sitl gz_x500_payload
%   Do not run setup_env / setup_sim at the same time (this function stops any process with the same names).
%   Logs of the last run stay in WSL: /tmp/tcn_env/{agent,gz_bridge,px4_bridge,tcn_node}.log
%   (Windows: \\wsl.localhost\Ubuntu-22.04\tmp\tcn_env).

    if nargin < 1
        stage = 'status';
    end
    if nargin < 2
        option = '';
    end

    persistent host_procs
    cfg = get_env_config();
    cfg.gcs_enable = strcmpi(option, 'gcs');
    if cfg.gcs_enable && any(cfg.node_sel == cfg.gcs_aux_codes)
        cfg.node_args = [cfg.node_args ' ' cfg.gcs_aux_args];
    end

    switch lower(strtrim(stage))
        case {'init', 'start', 'start_env'}
            host_procs = start_env(cfg, host_procs);
        case {'stop', 'stop_env'}
            host_procs = stop_env(cfg, host_procs);
        case 'status'
            print_status(cfg);
        otherwise
            error('tcn_run_callback:stage', 'Unknown stage "%s" (use init | stop | status).', stage);
    end
end

% =========================================================================
% Configuration
% =========================================================================
function cfg = get_env_config()
    cfg.distro          = 'Ubuntu-22.04';
    cfg.tmp_win         = sprintf('\\\\wsl.localhost\\%s\\tmp', cfg.distro);
    cfg.log_dir_win     = fullfile(cfg.tmp_win, 'tcn_env');
    cfg.run_sh          = 'tcn_env_run.sh';
    cfg.stop_sh         = 'tcn_env_stop.sh';
    cfg.status_sh       = 'tcn_env_status.sh';
    cfg.node_select_var = 'tcn_model_select';   % base-workspace variable set in InitParam_v2.m (integer code of the model)
    cfg.node_scripts    = {'tcn_node.py', 'tcn_node_v2d.py', 'tcn_node_v3.py', 'gru_node_v1.py', 'tcn_node_v2fast.py', 'tcn_node_v3a.py', 'tcn_node_v3afast.py', 'tcn_node_v2fast.py', 'tcn_node_v4.py', 'tcn_node_v4sched.py', 'gru_node_v2.py', 'gru_node_v2sched.py', 'gru_node_v2bsched.py', 'tcn_node_v5sched.py', 'tcn_node_v5npsched.py', 'tcn_node_v5lpsched.py', 'tcn_node_v5ssched.py', 'tcn_node_v5srsched.py', 'tcn_node_v5srgsched.py', 'tcn_node_v5srgfsched.py', 'tcn_node_v5srgbsched.py'};
    cfg.node_labels     = {'tcn_v2', 'tcn_v2d', 'tcn_v3', 'gru_v1', 'tcn_v2_fast', 'tcn_v3a', 'tcn_v3a_fast', 'tcn_v2_rawsp', 'tcn_v4', 'tcn_v4_sched', 'gru_v2', 'gru_v2_sched', 'gru_v2b_sched', 'tcn_v5_sched', 'tcn_v5np_sched', 'tcn_v5_lp_sched', 'tcn_v5s_sched', 'tcn_v5sr', 'tcn_v5srg', 'tcn_v5srgf', 'tcn_v5srgb'};
    cfg.node_extra_args = {'', '', '--no_gate', '--no_gate', '', '--no_gate', '--no_gate', '', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate', '--no_gate'};
    cfg.node_tunable_codes = 21;   % codes whose node reads the workspace variables below as command-line options
    cfg.node_tunables   = {'tcn_gain_start_xy', '--gain_start_xy', 2; 'tcn_gain_end_xy', '--gain_end_xy', 2; 'tcn_boost_lp_hz', '--boost_lp_hz', 1};   % {variable of InitParam_v2.m, option, element count}
    cfg.node_default    = 1;                    % code used when the workspace variable does not exist (old behaviour: tcn_node.py)
    cfg = resolve_node_selection(cfg);
    cfg.ready_timeout_s = 45;      % max wait for the four processes to be up
    cfg.stop_timeout_s  = 30;      % max wait for the stop script
    cfg.pid_file        = fullfile(tempdir, 'tcn_env_wsl_host_pids.txt');   % Windows PIDs of the wsl.exe hosts
    cfg.gcs_enable      = false;                 % set by tcn_run_callback('init', 'gcs')
    cfg.gcs_script      = 'gcs_gateway.py';      % in ~/Tcn_px4_ws
    cfg.gcs_aux_codes   = 21;                    % node codes that can send the hook-offset estimate to the gateway
    cfg.gcs_aux_args    = '--aux_udp 14652';     % port = AUX_PORT of gcs_gateway.py
    cfg.dds_profile     = '/tmp/fastdds_wsl.xml';   % Fast DDS profile written by the run script (unicast peer list)
    cfg.dds_peer_port_base = 7410;  % metatraffic unicast port of participant id 0 (domain 0): 7400 + 10
    cfg.dds_peer_count     = 25;    % participant ids 0..24 on this machine (WSL + Windows processes)
end

% =========================================================================
% model selection (tcn_model_select of InitParam_v2.m -> node file)
% =========================================================================
function cfg = resolve_node_selection(cfg)
    % Never errors: 'stop' and 'status' must work even when the variable is wrong. start_env rejects an invalid code.
    sel = cfg.node_default;
    in_ws = evalin('base', sprintf('exist(''%s'', ''var'') == 1', cfg.node_select_var));
    if in_ws
        sel = evalin('base', cfg.node_select_var);
    end
    ok = isnumeric(sel) && isscalar(sel) && isfinite(sel) && sel == round(sel) && sel >= 1 && sel <= numel(cfg.node_scripts);
    idx = cfg.node_default;
    if ok
        idx = sel;
    end
    cfg.node_sel = sel;
    cfg.node_valid = ok;
    cfg.node_from_workspace = in_ws;
    cfg.node_script = cfg.node_scripts{idx};
    cfg.node_args = cfg.node_extra_args{idx};
    cfg.node_tunable_error = '';
    if ok && any(sel == cfg.node_tunable_codes)
        for i = 1:size(cfg.node_tunables, 1)
            [nm, opt, n] = cfg.node_tunables{i, :};
            v = [];
            if evalin('base', sprintf('exist(''%s'', ''var'') == 1', nm))
                v = evalin('base', nm);
            end
            if ~isnumeric(v) || numel(v) ~= n || ~all(isfinite(v(:)))
                cfg.node_tunable_error = sprintf('%s must be a finite numeric vector with %d element(s) (set it in InitParam_v2.m)', nm, n);
                return;
            end
            cfg.node_args = [cfg.node_args ' ' opt sprintf(' %.6g', v)];
        end
    end
end

function txt = describe_value(v)
    try
        txt = mat2str(v);
    catch
        txt = '<unprintable>';
    end
end

% =========================================================================
% start_env
% =========================================================================
function host_procs = start_env(cfg, host_procs)
    fprintf('\n================ [TCN ENV: START] ================\n');

    if ~cfg.node_valid
        error('tcn_run_callback:nodeSelect', '%s = %s (%s) is not a valid model code: use 1..%d = %s.', cfg.node_select_var, ...
              describe_value(cfg.node_sel), class(cfg.node_sel), numel(cfg.node_labels), strjoin(cfg.node_labels, ' | '));
    end
    if ~isempty(cfg.node_tunable_error)
        error('tcn_run_callback:nodeTunable', 'Model code %d: %s.', cfg.node_sel, cfg.node_tunable_error);
    end
    if cfg.node_from_workspace
        src = sprintf('workspace %s', cfg.node_select_var);
    else
        src = sprintf('default, %s not found in the base workspace', cfg.node_select_var);
    end
    fprintf('[TCN ENV] model %d = %s -> %s %s (%s)\n', cfg.node_sel, cfg.node_labels{cfg.node_sel}, cfg.node_script, cfg.node_args, src);

    % Clean slate (also covers an InitFcn that ran without a matching StopFcn, e.g. Update Diagram)
    host_procs = stop_env(cfg, host_procs);

    write_scripts(cfg, 'run');

    cmd = sprintf('exec setsid -w bash /tmp/%s', cfg.run_sh);
    host_procs = struct('env', start_wsl_host(cfg, cmd));

    ready_file  = fullfile(cfg.log_dir_win, 'ready');
    failed_file = fullfile(cfg.log_dir_win, 'failed');
    t0 = tic;
    ok = false;
    why = '';
    while toc(t0) < cfg.ready_timeout_s
        if isfile(failed_file)
            why = ['process died: ' strtrim(read_text(failed_file))];
            break;
        end
        if isfile(ready_file)
            ok = true;
            break;
        end
        if host_procs.env.HasExited
            why = 'the WSL launcher exited early';
            break;
        end
        pause(0.5);
    end
    if ~ok && isempty(why)
        why = sprintf('not ready after %.0f s', cfg.ready_timeout_s);
    end

    if ~ok
        fprintf('[TCN ENV] FAILED: %s\n', why);
        print_log_tails(cfg);
        stop_env(cfg, host_procs);
        error('tcn_run_callback:start', '[TCN ENV] start failed: %s', why);
    end

    extra = '';
    if cfg.gcs_enable, extra = ', gcs_gateway'; end
    fprintf('[TCN ENV] ready in %.1f s: MicroXRCEAgent, ros_gz_bridge, px4_matlab_bridge, tcn_node%s.\n', toc(t0), extra);
    fprintf('[TCN ENV] logs: %s\n', cfg.log_dir_win);
    fprintf('[TCN ENV] Reminder: PX4 + Gazebo must be started separately in WSL (make px4_sitl gz_x500_payload).\n');
    fprintf('==================================================\n');
end

% =========================================================================
% stop_env
% =========================================================================
function host_procs = stop_env(cfg, host_procs)
    try
        if ~isfolder(cfg.tmp_win)
            system(sprintf('wsl.exe -d %s -- true', cfg.distro));   % wake WSL
        end
        write_scripts(cfg, 'stop');   % never rewrite the run script here: the launcher may be reading it
        [~, out_txt] = system(sprintf('wsl.exe -d %s -- bash /tmp/%s', cfg.distro, cfg.stop_sh));
        if contains(out_txt, 'STOP_OK')
            fprintf('[TCN ENV] stopped: no leftover process.\n');
        else
            warning('tcn_run_callback:stop', '[TCN ENV] stop incomplete. Script output:\n%s', out_txt);
        end
    catch err
        warning('tcn_run_callback:stop', '[TCN ENV] stop failed: %s', err.message);
    end

    % Release the Windows-side wsl.exe hosts (tracked objects first, then the persisted PID list)
    if isstruct(host_procs)
        fn = fieldnames(host_procs);
        for i = 1:numel(fn)
            p = host_procs.(fn{i});
            try
                if ~isempty(p) && ~p.HasExited
                    p.WaitForExit(1500);
                    if ~p.HasExited
                        p.Kill();
                    end
                end
                if ~isempty(p)
                    p.Dispose();
                end
            catch
            end
        end
    end
    host_procs = [];
    kill_persisted_win_pids(cfg.pid_file);
end

% =========================================================================
% status / logs
% =========================================================================
function print_status(cfg)
    write_scripts(cfg, 'status');
    [~, out_txt] = system(sprintf('wsl.exe -d %s -- bash /tmp/%s', cfg.distro, cfg.status_sh));
    fprintf('%s\n', out_txt);
    print_log_tails(cfg);
end

function print_log_tails(cfg)
    names = {'agent', 'gz_bridge', 'px4_bridge', 'tcn_node', 'gcs_gateway'};
    for i = 1:numel(names)
        f = fullfile(cfg.log_dir_win, [names{i} '.log']);
        if isfile(f)
            fprintf('--- %s.log (tail) ---\n%s\n', names{i}, tail_text(f, 6));
        end
    end
end

function txt = tail_text(fpath, n_lines)
    txt = '';
    try
        lines = splitlines(strtrim(read_text(fpath)));
        lines = lines(max(1, numel(lines) - n_lines + 1):end);
        txt = strjoin(lines, newline);
    catch
    end
end

function txt = read_text(fpath)
    txt = '';
    try
        txt = fileread(fpath);
    catch
    end
end

% =========================================================================
% WSL scripts (written with LF endings into WSL /tmp via the \\wsl.localhost share)
% =========================================================================
function write_scripts(cfg, which)
    run_lines = { ...
        '#!/usr/bin/env bash', ...
        '# Generated by tcn_run_callback.m. Starts the four ROS 2 side processes in one process group.', ...
        'LOG=/tmp/tcn_env', ...
        'rm -rf "$LOG"; mkdir -p "$LOG"', ...
        'echo $$ > /tmp/tcn_env.pgid', ...
        'WS_SETUP="$HOME/ros2_px4_ws/install/setup.bash"', ...
        'if [ ! -f "$WS_SETUP" ]; then echo "missing $WS_SETUP" > "$LOG/failed"; exit 1; fi', ...
        'source "$WS_SETUP"', ...
        'PIDS=(); NAMES=()', ...
        'cleanup() {', ...
        '    trap - TERM INT EXIT', ...
        '    for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done', ...
        '    for _ in $(seq 1 15); do', ...
        '        alive=0', ...
        '        for p in "${PIDS[@]}"; do if kill -0 "$p" 2>/dev/null; then alive=1; fi; done', ...
        '        if [ "$alive" -eq 0 ]; then break; fi', ...
        '        sleep 0.2', ...
        '    done', ...
        '    for p in "${PIDS[@]}"; do kill -KILL "$p" 2>/dev/null; done', ...
        '    exit 0', ...
        '}', ...
        'trap cleanup TERM INT EXIT', ...
        '', ...
        'MicroXRCEAgent udp4 -p 8888 > "$LOG/agent.log" 2>&1 &', ...
        'PIDS+=($!); NAMES+=(MicroXRCEAgent)', ...
        'sleep 2', ...
        '/opt/ros/humble/lib/ros_gz_bridge/parameter_bridge "/world/default/model/x500_payload_0/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model" --ros-args -r /world/default/model/x500_payload_0/joint_state:=/joint_states > "$LOG/gz_bridge.log" 2>&1 &', ...
        'PIDS+=($!); NAMES+=(ros_gz_bridge)', ...
        'sleep 2', ...
        'python3 -u "$HOME/px4_matlab_bridge.py" > "$LOG/px4_bridge.log" 2>&1 &', ...
        'PIDS+=($!); NAMES+=(px4_matlab_bridge)', ...
        ['( source /opt/ros/humble/setup.bash; cd "$HOME/Tcn_px4_ws" && exec python3 -u ' cfg.node_script ' ' cfg.node_args ' ) > "$LOG/tcn_node.log" 2>&1 &'], ...
        'PIDS+=($!); NAMES+=(tcn_node)', ...
        '', ...
        '# ready = bridge reported start, then every process still alive after a short settle time', ...
        'for _ in $(seq 1 40); do', ...
        '    if grep -q "PX4-MATLAB Bridge started" "$LOG/px4_bridge.log" 2>/dev/null; then break; fi', ...
        '    sleep 0.5', ...
        'done', ...
        'sleep 3', ...
        'dead=""', ...
        'for idx in "${!PIDS[@]}"; do', ...
        '    if ! kill -0 "${PIDS[$idx]}" 2>/dev/null; then dead="$dead ${NAMES[$idx]}"; fi', ...
        'done', ...
        'if [ -n "$dead" ]; then echo "$dead" > "$LOG/failed"; else echo ok > "$LOG/ready"; fi', ...
        'wait' ...
    };

    % WSL runs in mirrored networking mode: Windows ROS 2 processes (libmwros2server of Simulink/MATLAB) share the UDP
    % port space with WSL. Fast DDS multicast discovery (239.255.0.1:7400) then no longer reaches the WSL participants:
    % the bridge printed 'Waiting for data...' forever and `ros2 node list` inside WSL was empty, while PX4 and the agent
    % were fine (measured: 0 of 40 messages between two WSL processes; 100+ with the peer list below, also Windows -> WSL).
    % Fix: unicast discovery to localhost on the metatraffic ports of participant ids 0..N-1 (port = base + 2*id).
    peer_lines = cell(1, cfg.dds_peer_count);
    for k = 1:cfg.dds_peer_count
        peer_lines{k} = sprintf('<locator><udpv4><address>127.0.0.1</address><port>%d</port></udpv4></locator>', ...
            cfg.dds_peer_port_base + 2 * (k - 1));
    end
    dds_lines = [ ...
        {sprintf('export FASTRTPS_DEFAULT_PROFILES_FILE=%s', cfg.dds_profile), ...
         sprintf('cat > %s <<XMLEOF', cfg.dds_profile), ...
         '<?xml version="1.0" encoding="UTF-8"?>', ...
         '<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">', ...
         '  <participant profile_name="wsl_peers" is_default_profile="true">', ...
         '    <rtps><builtin><initialPeersList>'}, ...
        peer_lines, ...
        {'    </initialPeersList></builtin></rtps>', ...
         '  </participant>', ...
         '</profiles>', ...
         'XMLEOF'} ...
    ];
    if cfg.gcs_enable
        idx_node = find(strcmp(run_lines, 'PIDS+=($!); NAMES+=(tcn_node)'), 1);
        gcs_lines = { ...
            ['( cd "$HOME/Tcn_px4_ws" && exec python3 -u ' cfg.gcs_script ' ) > "$LOG/gcs_gateway.log" 2>&1 &'], ...
            'PIDS+=($!); NAMES+=(gcs_gateway)' };
        run_lines = [run_lines(1:idx_node), gcs_lines, run_lines(idx_node+1:end)];
    end
    idx_setup = find(strcmp(run_lines, 'source "$WS_SETUP"'), 1);
    run_lines = [run_lines(1:idx_setup), dds_lines, run_lines(idx_setup+1:end)];

    stop_lines = { ...
        '#!/usr/bin/env bash', ...
        '# Generated by tcn_run_callback.m. Stops the TCN ROS 2 side cleanly; prints STOP_OK when nothing is left.', ...
        'PAT="[M]icroXRCEAgent udp4 -p 8888|[r]os_gz_bridge/parameter_bridge|[p]x4_matlab_bridge[.]py|[t]cn_node[a-z0-9_]*[.]py|[g]ru_node[a-z0-9_]*[.]py|[g]cs_gateway[.]py|[t]cn_env_run[.]sh"', ...
        'PGID=$(tr -dc "0-9" < /tmp/tcn_env.pgid 2>/dev/null)', ...
        'SELF=$(ps -o pgid= -p $$ 2>/dev/null | tr -d " ")', ...
        'send_group() {', ...
        '    if [ -n "$PGID" ] && [ "$PGID" -gt 1 ] && [ "$PGID" != "$SELF" ]; then kill "-$1" -- "-$PGID" 2>/dev/null; fi', ...
        '}', ...
        'send_group TERM', ...
        'pkill -TERM -f "$PAT" 2>/dev/null', ...
        'for _ in $(seq 1 20); do', ...
        '    pgrep -f "$PAT" > /dev/null 2>&1 || break', ...
        '    sleep 0.2', ...
        'done', ...
        'if pgrep -f "$PAT" > /dev/null 2>&1; then', ...
        '    send_group KILL', ...
        '    pkill -KILL -f "$PAT" 2>/dev/null', ...
        '    sleep 0.5', ...
        'fi', ...
        'rm -f /tmp/tcn_env.pgid /tmp/tcn_env/ready /tmp/tcn_env/failed', ...
        'if pgrep -f "$PAT" > /dev/null 2>&1; then echo STOP_INCOMPLETE; pgrep -af "$PAT"; exit 1; fi', ...
        'echo STOP_OK', ...
        'exit 0' ...
    };

    status_lines = { ...
        '#!/usr/bin/env bash', ...
        'PAT="[M]icroXRCEAgent udp4 -p 8888|[r]os_gz_bridge/parameter_bridge|[p]x4_matlab_bridge[.]py|[t]cn_node[a-z0-9_]*[.]py|[g]ru_node[a-z0-9_]*[.]py|[g]cs_gateway[.]py|[t]cn_env_run[.]sh"', ...
        'echo "pid ppid pgid etimes %cpu command"', ...
        'ps -eo pid,ppid,pgid,etimes,pcpu,args | grep -E "$PAT" | grep -v grep | cut -c1-150', ...
        'echo "ready: $(cat /tmp/tcn_env/ready 2>/dev/null) failed: $(cat /tmp/tcn_env/failed 2>/dev/null)"', ...
        'exit 0' ...
    };

    if ~isfolder(cfg.tmp_win)
        system(sprintf('wsl.exe -d %s -- true', cfg.distro));
    end
    switch which
        case 'run',    target = cfg.run_sh;    lines = run_lines;
        case 'stop',   target = cfg.stop_sh;   lines = stop_lines;
        case 'status', target = cfg.status_sh; lines = status_lines;
        otherwise, error('tcn_run_callback:write', 'unknown script "%s"', which);
    end
    if ~write_lf(fullfile(cfg.tmp_win, target), strjoin(lines, newline))
        error('tcn_run_callback:write', '[TCN ENV] cannot write %s into %s (is WSL %s running?)', target, cfg.tmp_win, cfg.distro);
    end
end

function ok = write_lf(fpath, txt)
    ok = false;
    fid = fopen(fpath, 'w');
    if fid < 0
        return;
    end
    cleaner = onCleanup(@() fclose(fid));
    fwrite(fid, [txt newline], 'char');
    ok = true;
end

% =========================================================================
% Windows-side host processes (wsl.exe), same pattern as simulink_run_callbacks.m
% =========================================================================
function proc = start_wsl_host(cfg, bash_cmd)
    args = sprintf('-d %s -- bash -lc "%s"', cfg.distro, strrep(bash_cmd, '"', '\"'));
    psi = System.Diagnostics.ProcessStartInfo('wsl.exe', args);
    psi.UseShellExecute = false;
    psi.CreateNoWindow  = true;
    proc = System.Diagnostics.Process.Start(psi);
    if ~isempty(proc)
        try
            fid = fopen(cfg.pid_file, 'a');
            if fid > 0
                fprintf(fid, '%d\n', round(double(proc.Id)));
                fclose(fid);
            end
        catch
        end
    end
end

function kill_persisted_win_pids(pid_file)
    if ~isfile(pid_file)
        return;
    end
    try
        pids = unique(sscanf(fileread(pid_file), '%d'));
    catch
        pids = [];
    end
    for i = 1:numel(pids)
        if pids(i) <= 0
            continue;
        end
        try
            p = System.Diagnostics.Process.GetProcessById(int32(pids(i)));
            % Only kill real wsl.exe hosts, never a reused PID of something else
            if ~p.HasExited && strcmpi(char(p.ProcessName), 'wsl')
                p.Kill();
                p.WaitForExit(1500);
            end
            p.Dispose();
        catch
            % already gone
        end
    end
    try
        delete(pid_file);
    catch
    end
end
