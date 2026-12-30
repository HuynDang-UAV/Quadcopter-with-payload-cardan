function simulink_run_callbacks(stage)
% SIMULINK_RUN_CALLBACKS
% Dieu phoi tron vong doi khi bam nut Run trong Simulink:
%   - 'install_flip_monitor': Kiem tra khoi dau do telemetry (cfg.telemetry_probe_block); KHONG them Scope nao (giam sat lat doc RuntimeObject)
%   - 'init'    : Random (mp, L, lx, ly, quy dao) -> cap nhat model.sdf -> nap Collect__InitParam_V<n>.m
%                 -> mo WSL2 PX4+Gazebo -> cho 'Ready for takeoff!'
%   - 'start'   : Bat dong bo thoi gian; chi ARM sau khi Gazebo/PX4 san sang,
%                 Simulink running va khoi dau do telemetry nhan duoc mau khac 0 dau tien; dung neu drone lat
%   - 'stop'    : Luu out.raw_log & out.val_log ra CSV neu episode hop le, roi tat Gazebo/PX4
%   - 'cleanup' : (Hoac 'abort') Cuong che dung timer va tat toan bo tien trinh Gazebo/PX4
%
% DIEU KIEN DUNG MO PHONG (MOI):
%   Mo phong dung khi drone dang ha canh va do cao h = -z_NED <= cfg.stop_h_factor * L
%   (mac dinh 1.25 * L) -> tai treo con cach dat ~0.25 * L, tranh va cham tai-dat.
%   Dieu kien nay thuc hien bang khoi Stop Simulation TRONG model Simulink, dung 2 bien
%   Base Workspace do callback nap: h_stop [m] va t_stop_gate [s].
%     stop_cond = (t >= t_stop_gate  hoac phase_land) AND (h <= h_stop)
%   StopTime cua Simulink chi con la moc an toan (t_total_sim + cfg.stop_extra_s).

    persistent sync_timer init_guard_timer arm_timer run_ctx wsl_procs is_finalizing

    if isempty(is_finalizing)
        is_finalizing = false;
    end

    cfg = get_pipeline_config();

    switch lower(strtrim(stage))
        case 'install_flip_monitor'
            verify_telemetry_probe(bdroot, cfg.telemetry_probe_block);

        % =================================================================
        % 1. INITFCN: RANDOM THONG SO -> GHI MODEL.SDF -> KHOI DONG GAZEBO
        % =================================================================
        case 'init'
            fprintf('\n================ [SIMULINK RUN: INIT] ================\n');

            try
            % Cho toi da 6s neu phien Stop truoc van dang luu du lieu/don dep
            % de tranh timer PostStopSaver kill nham Gazebo cua phien moi
            t_wait = tic;
            while is_finalizing && toc(t_wait) < 6.0
                pause(0.1);
            end
            is_finalizing = false;

            stop_pipeline_timers(true);
            sync_timer       = [];
            init_guard_timer = [];
            arm_timer        = [];
            run_ctx          = [];
            wsl_procs        = cleanup_wsl_processes(cfg, wsl_procs);

            % Bao ve toan bo giai doan INIT truoc Ctrl+C va moi ngoai le
            % bang catch trong cung invocation, tranh luu nested onCleanup qua timer.

            if ~isfolder(cfg.save_root)
                mkdir(cfg.save_root);
            end

            % Dam bao ham update_x500_payload_sdf co tren MATLAB path
            if isempty(which('update_x500_payload_sdf'))
                addpath(cfg.project_dir);
            end

            % Random thong so vat ly tai treo
            rng('shuffle');
            mp_cmd = cfg.mp_range(1) + diff(cfg.mp_range) * rand();
            L_val  = cfg.L_range(1)  + diff(cfg.L_range)  * rand();
            [lx_val, ly_val] = sample_hook_offset(cfg);

            % Cap nhat model.sdf TRUOC KHI Gazebo spawn mo hinh
            [sdf_ok, mp_eff] = update_x500_payload_sdf( ...
                L_val, mp_cmd, cfg.sdf_path, ...
                lx_val, ly_val, cfg.lz_off, cfg.damping, cfg.friction);
            if ~sdf_ok
                error('[INIT] Khong the cap nhat model.sdf tai: %s', cfg.sdf_path);
            end
            fprintf('[INIT] Da cap nhat model.sdf: mp = %.4f kg | L = %.4f m | lx = %.4f m | ly = %.4f m\n', ...
                mp_eff, L_val, lx_val, ly_val);

            % Random cau hinh quy dao (dam bao >= 100 mau voi Ts = 0.02 s)
            traj_cfg = sample_random_trajectory_params(cfg);
            fprintf('[INIT] Quy dao random: loai=%d | T_traj=%.2fs (~%d mau @ %.0fHz) | seed=%d\n', ...
                traj_cfg.ob_type, traj_cfg.T_traj, round(traj_cfg.T_traj / cfg.Ts), ...
                1/cfg.Ts, traj_cfg.seed);

            % Nap Collect__InitParam_V<n>.m (voi L_val random) + bien quy dao len Base Workspace
            publish_all_workspace_params(mp_eff, L_val, lx_val, ly_val, traj_cfg, cfg);
            fprintf('[INIT] Dieu kien dung: h <= %.3f m (= %.2f x L) khi ha canh (gate t >= %.2fs) | StopTime an toan = %.2fs\n', ...
                cfg.stop_h_factor * L_val, cfg.stop_h_factor, traj_cfg.t_stop_gate, ...
                traj_cfg.t_total_sim + cfg.stop_extra_s);

            % Khoi dong Gazebo + PX4 SITL + stats watcher trong WSL2 (giu phien host song)
            wsl_procs = launch_wsl_gazebo_and_watcher(cfg);
            [ready_ok, rtf_init, gz_t0, err_msg] = wait_for_gz_px4_ready(cfg, wsl_procs);
            if ~ready_ok
                error('[INIT] Gazebo/PX4 khoi dong that bai: %s', err_msg);
            end
            fprintf('[INIT] Gazebo/PX4 da san sang (Ready for takeoff!) | RTF_init = %.3f | gz_t0 = %.3f s\n', ...
                rtf_init, gz_t0);
            append_arm_log(cfg, sprintf( ...
                'GAZEBO_READY rtf=%.3f gz_t0=%.3f s', rtf_init, gz_t0));

            % Cau hinh Pacing ban dau cho Simulink (khong luu de giu nguyen file .slx)
            model_name = bdroot;
            init_pace  = min(max(rtf_init, cfg.pacing_min), cfg.pacing_max);
            if ~cfg.sync_pacing_enable
                init_pace = cfg.pacing_fixed_rate;
            end
            set_param(model_name, 'EnablePacing', 'on');
            set_param(model_name, 'PacingRate', num2str(init_pace, '%.4f'));

            % Luu ngu canh phien chay cho StartFcn va StopFcn
            run_ctx = struct( ...
                'model_name',       model_name, ...
                'mp_cmd',           mp_cmd, ...
                'mp_true',          mp_eff, ...
                'L_true',           L_val, ...
                'lx_true',          lx_val, ...
                'ly_true',          ly_val, ...
                'traj_cfg',         traj_cfg, ...
                'rtf_init',         rtf_init, ...
                'gz_t0',            gz_t0, ...
                'gz_anchor',        NaN, ...
                'pacing_rate',      init_pace, ...
                'start_wall',       tic, ...
                'start_observed',   false, ...
                'stop_grace_ticks', 0, ...
                'is_armed',         false, ...
                'arm_attempts',     0, ...
                'telemetry_ready',  false, ...
                'arm_failure_reason', '', ...
                'flip_tilt_count',  0, ...
                'flip_monitor_ready', false, ...
                'flip_monitor_disabled', false, ...
                'flip_monitor_miss_count', 0, ...
                'flip_detected',    false, ...
                'flip_monitor_failed', false, ...
                'flip_detail',      '' ...
            );

            % Giu ARM watchdog trong khi mo hinh bien dich va khoi dong.
            if cfg.auto_arm_enabled
                start_auto_arm_timer();
            end

            % Bat watchdog theo doi giai doan bien dich giua InitFcn va StartFcn:
            % Neu Simulink bao loi bien dich, Ctrl+C khi bien dich hoac Ctrl+D,
            % StartFcn/StopFcn se KHONG duoc goi -> watchdog tu dong tat Gazebo/PX4.
            if ~isempty(model_name) && bdIsLoaded(model_name)
                cur_status = get_param(model_name, 'SimulationStatus');
                if any(strcmpi(cur_status, {'initializing', 'updating'}))
                    init_guard_timer = timer( ...
                        'Name',          'SimulinkInitGuardTimer', ...
                        'ExecutionMode', 'fixedSpacing', ...
                        'StartDelay',    1.0, ...
                        'Period',        0.5, ...
                        'BusyMode',      'drop', ...
                        'TimerFcn',      @(~,~) init_guard_step() ...
                    );
                    start(init_guard_timer);
                end
            end
            catch ME
                fprintf(2, '\n[INIT ABORT] Loi trong InitFcn: %s\n', ME.message);
                stop_pipeline_timers(false);
                sync_timer       = [];
                init_guard_timer = [];
                arm_timer        = [];
                run_ctx          = [];
                try
                    wsl_procs = cleanup_wsl_processes(cfg, wsl_procs);
                catch cleanup_error
                    fprintf(2, '[INIT ABORT] Loi khi don Gazebo/PX4: %s\n', ...
                        cleanup_error.message);
                end
                rethrow(ME);
            end

        % =================================================================
        % 2. STARTFCN: DONG BO THOI GIAN + CHO READY ROI GUI ARM
        % =================================================================
        case 'start'
            stop_named_timers({'SimulinkInitGuardTimer'});
            init_guard_timer = [];

            if isempty(run_ctx)
                return;
            end
            run_ctx.stop_grace_ticks = 0;
            run_ctx.flip_tilt_count = 0;
            run_ctx.flip_monitor_ready = false;
            run_ctx.flip_monitor_disabled = false;
            run_ctx.flip_monitor_miss_count = 0;
            run_ctx.flip_detected = false;
            run_ctx.flip_monitor_failed = false;
            run_ctx.flip_detail = '';

            stop_named_timers({'SimulinkGzSyncTimer'});
            sync_timer = [];

            sync_timer = timer( ...
                'Name',          'SimulinkGzSyncTimer', ...
                'ExecutionMode', 'fixedSpacing', ...
                'Period',        cfg.sync_period_s, ...
                'BusyMode',      'drop', ...
                'TimerFcn',      @(~,~) sync_pacing_step() ...
            );
            start(sync_timer);
            fprintf('[SYNC] Da bat bo dong bo thoi gian Simulink <-> Gazebo (T_poll = %.2fs).\n', ...
                cfg.sync_period_s);

            if cfg.auto_arm_enabled && isempty(arm_timer)
                start_auto_arm_timer();
            end

        % =================================================================
        % 3. STOPFCN: FLUSH OUT.RAW_LOG / OUT.VAL_LOG -> LUU FILE CSV -> TAT GZ
        % =================================================================
        case 'stop'
            stop_pipeline_timers(false);
            sync_timer       = [];
            init_guard_timer = [];
            arm_timer        = [];

            if isempty(run_ctx)
                wsl_procs = cleanup_wsl_processes(cfg, wsl_procs);
                return;
            end

            ctx_snapshot = run_ctx;
            run_ctx      = [];
            procs_snap   = wsl_procs;
            wsl_procs    = [];
            is_finalizing = true;

            % Dung one-shot timer 0.15s vi Simulink chi ghi bien 'out' ra Base Workspace
            % NGAY SAU KHI StopFcn ket thuc (tranh bay doc nham du lieu cu).
            try
                save_tmr = timer( ...
                    'Name',          'SimulinkPostStopSaver', ...
                    'ExecutionMode', 'singleShot', ...
                    'StartDelay',    0.15, ...
                    'TimerFcn',      @(tObj,~) run_post_stop_finalize(tObj, ctx_snapshot, procs_snap) ...
                );
                start(save_tmr);
            catch ME
                is_finalizing = false;
                fprintf(2, '[STOP WARN] Khong tao duoc PostStopSaver (%s) -> tat Gazebo/PX4 ngay.\n', ME.message);
                cleanup_wsl_processes(cfg, procs_snap);
            end

        % =================================================================
        % 4. CLEANUP / ABORT: TAT CUONG CHE (DUNG CHO CLOSEFCN HOAC GOI TAY)
        % =================================================================
        case {'cleanup', 'abort'}
            fprintf('[CLEANUP] Dang dung toan bo timer va tat tien trinh Gazebo/PX4...\n');
            stop_pipeline_timers(true);
            sync_timer       = [];
            init_guard_timer = [];
            arm_timer        = [];
            run_ctx          = [];
            is_finalizing    = false;
            wsl_procs        = cleanup_wsl_processes(cfg, wsl_procs);
    end

    % ---------------------------------------------------------------------
    % NESTED WATCHDOG: PHAT HIEN SIMULINK LOI BIEN DICH / DUNG TRUOC START
    % ---------------------------------------------------------------------
    function init_guard_step()
        if isempty(run_ctx)
            stop_named_timers({'SimulinkInitGuardTimer'});
            init_guard_timer = [];
            return;
        end

        if ~bdIsLoaded(run_ctx.model_name)
            fprintf(2, '[GUARD] Mo hinh Simulink da bi dong truoc khi Start -> tat Gazebo/PX4.\n');
            stop_pipeline_timers(false);
            sync_timer       = [];
            init_guard_timer = [];
            arm_timer        = [];
            run_ctx          = [];
            wsl_procs        = cleanup_wsl_processes(cfg, wsl_procs);
            return;
        end

        st = get_param(run_ctx.model_name, 'SimulationStatus');
        if strcmpi(st, 'running')
            stop_named_timers({'SimulinkInitGuardTimer'});
            init_guard_timer = [];
            return;
        end

        if strcmpi(st, 'stopped')
            fprintf(2, '[GUARD] Simulink dung/loi sau Init truoc khi Start -> tu dong tat Gazebo/PX4.\n');
            stop_pipeline_timers(false);
            sync_timer       = [];
            init_guard_timer = [];
            arm_timer        = [];
            run_ctx          = [];
            wsl_procs        = cleanup_wsl_processes(cfg, wsl_procs);
        end
    end

    function abort_for_flip(reason, sim_t, monitor_failed)
        run_ctx.flip_detail = reason;
        if monitor_failed
            run_ctx.flip_monitor_failed = true;
            event = 'FLIP_MONITOR_FAILURE';
            fprintf(2, '[FLIP MONITOR FAIL] %s\n', reason);
        else
            run_ctx.flip_detected = true;
            event = 'FLIP DETECTED';
            fprintf(2, '[FLIP DETECTED] %s\n', reason);
        end
        append_flip_log(cfg, sprintf('%s sim_t=%.3f s %s', event, sim_t, reason));

        if bdIsLoaded(run_ctx.model_name) && ...
                strcmpi(get_param(run_ctx.model_name, 'SimulationStatus'), 'running')
            try
                set_param(run_ctx.model_name, 'SimulationCommand', 'stop');
            catch ME
                append_flip_log(cfg, sprintf( ...
                    'STOP_ERROR sim_t=%.3f s error="%s"', sim_t, ME.message));
                fprintf(2, '[FLIP] Khong dung duoc Simulink sau khi phat hien su co: %s\n', ...
                    ME.message);
            end
        end
    end

    % ---------------------------------------------------------------------
    % NESTED CALLBACK: GUI `commander arm` SAU KHI KHOI DAU DO CO TELEMETRY
    % ---------------------------------------------------------------------
    function auto_arm_step()
        if isempty(run_ctx) || ~bdIsLoaded(run_ctx.model_name)
            stop_named_timers({'SimulinkAutoArmTimer'});
            arm_timer = [];
            return;
        end

        if run_ctx.is_armed
            stop_named_timers({'SimulinkAutoArmTimer'});
            arm_timer = [];
            return;
        end

        sim_status = get_param(run_ctx.model_name, 'SimulationStatus');
        if strcmpi(sim_status, 'stopped')
            if run_ctx.start_observed
                stop_named_timers({'SimulinkAutoArmTimer'});
                arm_timer = [];
            end
            return;
        end

        % Chi gui lenh arm khi Simulink thuc su dang o trang thai 'running'
        if ~strcmpi(sim_status, 'running')
            return;
        end

        if ~run_ctx.start_observed
            run_ctx.start_wall = tic;
            run_ctx.start_observed = true;
            append_arm_log(cfg, 'SIMULATION_RUNNING; beginning telemetry and ARM checks');
        end

        sim_t = get_param(run_ctx.model_name, 'SimulationTime');
        if sim_t < cfg.arm_min_sim_time_s
            if toc(run_ctx.start_wall) >= cfg.telemetry_ready_timeout_s
                fail_arm(sprintf( ...
                    'Simulink did not advance to %.2f s within %.1f s', ...
                    cfg.arm_min_sim_time_s, cfg.telemetry_ready_timeout_s), sim_t);
            end
            return;
        end

        if ~run_ctx.telemetry_ready
            [probe_ready, probe_detail] = probe_has_telemetry( ...
                run_ctx.model_name, cfg.telemetry_probe_block, cfg.telemetry_nonzero_eps);
            if ~probe_ready
                if toc(run_ctx.start_wall) >= cfg.telemetry_ready_timeout_s
                    fail_arm(sprintf( ...
                        'PX4 telemetry did not reach Simulink within %.1f s: %s', ...
                        cfg.telemetry_ready_timeout_s, probe_detail), sim_t);
                end
                return;
            end
            run_ctx.telemetry_ready = true;
            append_arm_log(cfg, sprintf( ...
                'TELEMETRY_READY block=%s sim_t=%.3f s (%s)', ...
                cfg.telemetry_probe_block, sim_t, probe_detail));
        end

        run_ctx.arm_attempts = run_ctx.arm_attempts + 1;
        [armed_ok, detail_msg] = arm_px4_via_commander(cfg);
        if armed_ok
            run_ctx.is_armed = true;
            fprintf('[ARM OK] PX4 da ARMED (lan thu %d/%d, sim_t = %.2fs | %s).\n', ...
                run_ctx.arm_attempts, cfg.arm_max_retries, sim_t, detail_msg);
            append_arm_log(cfg, sprintf( ...
                'ARM_OK attempt=%d/%d sim_t=%.3f s verification="%s"', ...
                run_ctx.arm_attempts, cfg.arm_max_retries, sim_t, ...
                detail_msg));
            stop_named_timers({'SimulinkAutoArmTimer'});
            arm_timer = [];
            return;
        end

        fprintf('[ARM RETRY %d/%d] Chua xac nhan ARMED (sim_t = %.2fs): %s\n', ...
            run_ctx.arm_attempts, cfg.arm_max_retries, sim_t, detail_msg);
        append_arm_log(cfg, sprintf( ...
            'ARM_RETRY attempt=%d/%d sim_t=%.3f s verification="%s"', ...
            run_ctx.arm_attempts, cfg.arm_max_retries, sim_t, ...
            detail_msg));

        if run_ctx.arm_attempts >= cfg.arm_max_retries
            cmd_tail = read_commander_log_tail(cfg.gz_log_win, 6);
            fail_arm(sprintf( ...
                'PX4 arm was not confirmed after %d attempts. Last detail: %s | commander log: %s', ...
                cfg.arm_max_retries, detail_msg, cmd_tail), sim_t);
        end
    end

    function fail_arm(reason, sim_t)
        run_ctx.arm_failure_reason = reason;
        fprintf(2, '[ARM FAIL] %s\n', reason);
        append_arm_log(cfg, sprintf('ARM_FAIL sim_t=%.3f s reason="%s"', sim_t, reason));
        stop_named_timers({'SimulinkAutoArmTimer'});
        arm_timer = [];

        if bdIsLoaded(run_ctx.model_name) && ...
                strcmpi(get_param(run_ctx.model_name, 'SimulationStatus'), 'running')
            try
                set_param(run_ctx.model_name, 'SimulationCommand', 'stop');
            catch ME
                append_arm_log(cfg, sprintf( ...
                    'ARM_FAIL_STOP_ERROR sim_t=%.3f s error="%s"', sim_t, ME.message));
                fprintf(2, '[ARM FAIL] Khong dung duoc Simulink sau khi arm that bai: %s\n', ...
                    ME.message);
            end
        end
    end

    % ---------------------------------------------------------------------
    % NESTED WRAPPER: DAM BAO RESET CO is_finalizing SAU KHI LUU & DON DEP
    % ---------------------------------------------------------------------
    function run_post_stop_finalize(tObj, ctx_snap, procs_snap)
        reset_flag = onCleanup(@() clear_finalizing_flag()); %#ok<NASGU>
        finalize_and_save_run(tObj, ctx_snap, cfg, procs_snap);
    end

    function start_auto_arm_timer()
        stop_named_timers({'SimulinkAutoArmTimer'});
        arm_timer = timer( ...
            'Name',          'SimulinkAutoArmTimer', ...
            'ExecutionMode', 'fixedSpacing', ...
            'StartDelay',    cfg.arm_delay_s, ...
            'Period',        cfg.arm_retry_period_s, ...
            'BusyMode',      'drop', ...
            'TimerFcn',      @(~,~) auto_arm_step() ...
        );
        start(arm_timer);
        fprintf('[ARM] Watchdog da bat; cho Simulink running va telemetry PX4 (delay = %.2fs).\n', ...
            cfg.arm_delay_s);
        append_arm_log(cfg, sprintf( ...
            'ARM_WATCHDOG_STARTED probe=%s; waiting for SimulationStatus=running', ...
            cfg.telemetry_probe_block));
    end

    function clear_finalizing_flag()
        is_finalizing = false;
    end

    % ---------------------------------------------------------------------
    % NESTED CALLBACK: DIEU CHINH PACING RATE THEO /CLOCK CUA GAZEBO
    % ---------------------------------------------------------------------
    function sync_pacing_step()
        if isempty(run_ctx)
            stop_named_timers({'SimulinkGzSyncTimer'});
            sync_timer = [];
            return;
        end

        if ~bdIsLoaded(run_ctx.model_name)
            fprintf(2, '[SYNC] Mo hinh Simulink da bi dong dot ngot -> tat Gazebo/PX4.\n');
            stop_pipeline_timers(false);
            sync_timer       = [];
            init_guard_timer = [];
            arm_timer        = [];
            run_ctx          = [];
            wsl_procs        = cleanup_wsl_processes(cfg, wsl_procs);
            return;
        end

        sim_status = get_param(run_ctx.model_name, 'SimulationStatus');
        if strcmpi(sim_status, 'stopped')
            % Cho 3 chu ky (~0.6s) de StopFcn binh thuong kip chay; neu van chua
            % duoc don dep (bi ngat bat thuong), tu dong tat Gazebo/PX4.
            run_ctx.stop_grace_ticks = run_ctx.stop_grace_ticks + 1;
            if run_ctx.stop_grace_ticks >= 3
                fprintf(2, '[SYNC] Simulink da dung nhung StopFcn khong chay -> tu dong tat Gazebo/PX4.\n');
                stop_pipeline_timers(false);
                sync_timer       = [];
                init_guard_timer = [];
                arm_timer        = [];
                run_ctx          = [];
                wsl_procs        = cleanup_wsl_processes(cfg, wsl_procs);
            end
            return;
        end

        if ~strcmpi(sim_status, 'running')
            return;
        end
        run_ctx.stop_grace_ticks = 0;

        sim_t = get_param(run_ctx.model_name, 'SimulationTime');
        if ~run_ctx.flip_monitor_disabled
            [attitude_ready, roll_deg, pitch_deg, attitude_detail] = ...
                read_flip_attitude(run_ctx.model_name, cfg.telemetry_probe_block);
            if attitude_ready
                run_ctx.flip_monitor_ready = true;
                run_ctx.flip_monitor_miss_count = 0;
                if abs(roll_deg) >= cfg.flip_tilt_deg || abs(pitch_deg) >= cfg.flip_tilt_deg
                    run_ctx.flip_tilt_count = run_ctx.flip_tilt_count + 1;
                    if run_ctx.flip_tilt_count >= cfg.flip_confirm_samples
                        abort_for_flip(sprintf( ...
                            'roll=%.1f deg pitch=%.1f deg threshold=%.1f deg', ...
                            roll_deg, pitch_deg, cfg.flip_tilt_deg), sim_t, false);
                        return;
                    end
                else
                    run_ctx.flip_tilt_count = 0;
                end
            else
                run_ctx.flip_tilt_count = 0;
                if run_ctx.flip_monitor_ready
                    run_ctx.flip_monitor_miss_count = run_ctx.flip_monitor_miss_count + 1;
                    if run_ctx.flip_monitor_miss_count >= cfg.flip_monitor_miss_limit
                        abort_for_flip(sprintf('Flip monitor lost attitude telemetry: %s', ...
                            attitude_detail), sim_t, true);
                        return;
                    end
                elseif toc(run_ctx.start_wall) >= cfg.flip_monitor_start_timeout_s
                    run_ctx.flip_monitor_disabled = true;
                    run_ctx.flip_detail = attitude_detail;
                    warning('simulink_run_callbacks:FlipMonitorUnavailable', ...
                        ['Live flip monitor is unavailable (%s). Continuing simulation; ', ...
                        'the post-run raw_log check remains enabled.'], attitude_detail);
                    append_flip_log(cfg, sprintf( ...
                        'LIVE_MONITOR_UNAVAILABLE sim_t=%.3f s reason="%s" fallback=out.raw_log', ...
                        sim_t, attitude_detail));
                end
            end
        end

        if ~cfg.sync_pacing_enable
            return;
        end

        [has_gz, gz_sim_t, gz_rtf, gz_paused] = read_gz_stats(cfg.gz_stats_win);
        if ~has_gz || gz_paused
            return;
        end

        if isnan(run_ctx.gz_anchor) && sim_t > 0
            run_ctx.gz_anchor = gz_sim_t - sim_t;
        end
        if isnan(run_ctx.gz_anchor)
            return;
        end

        gz_elapsed = gz_sim_t - run_ctx.gz_anchor;
        lead_s     = sim_t - gz_elapsed; % > 0: Simulink nhanh hon gz; < 0: Simulink cham hon gz

        base_rtf = gz_rtf;
        if ~isfinite(base_rtf) || base_rtf <= 0.05
            base_rtf = run_ctx.pacing_rate;
        end

        % Bo dieu khien P giu sai lech thoi gian |sim_t - gz_dt| -> 0
        target_rate = base_rtf - cfg.sync_kp * lead_s;
        if lead_s > cfg.max_sim_lead_s
            target_rate = cfg.pacing_min;
        end
        target_rate = min(max(target_rate, cfg.pacing_min), cfg.pacing_max);

        if abs(target_rate - run_ctx.pacing_rate) >= 0.02
            run_ctx.pacing_rate = target_rate;
            try
                set_param(run_ctx.model_name, 'PacingRate', num2str(target_rate, '%.4f'));
            catch
            end
        end
    end
end

% =========================================================================
% CAU HINH DUONG DAN & THAM SO HE THONG
% =========================================================================
function cfg = get_pipeline_config()
    cfg.project_dir      = fileparts(mfilename('fullpath'));   % project root = folder of this file (keep the .m files in the root)
    % Phien ban mo hinh thu thap (Collect__Quad_Pay_SMC_Adaptive_TCN_V<n>) -> file tham so + thu muc dataset rieng.
    % auto_collect_uav_dataset_v<n>.py dat py_param_script / py_dataset_dir (duong dan tuyet doi); chay tay thi suy ra tu ten model.
    model_ver            = collect_model_version();
    cfg.save_root        = read_collector_text('py_dataset_dir', fullfile(cfg.project_dir, default_dataset_name(model_ver)));
    cfg.param_script     = read_collector_text('py_param_script', fullfile(cfg.project_dir, default_param_name(model_ver)));   % Nguon DUY NHAT cua thong so vat ly/SMC/RLS (che do thu thap)
    cfg.wsl_distro       = 'Ubuntu-22.04';
    cfg.px4_dir_wsl      = '~/PX4-Autopilot';
    cfg.wsl_tmp_win      = sprintf('\\\\wsl.localhost\\%s\\tmp', cfg.wsl_distro);
    cfg.win_pid_file     = fullfile(tempdir, 'simulink_x500_wsl_host_pids.txt');
    cfg.sdf_path         = '\\wsl.localhost\Ubuntu-22.04\home\drone\PX4-Autopilot\Tools\simulation\gz\models\x500_payload\model.sdf';
    cfg.gz_stats_win     = '\\wsl.localhost\Ubuntu-22.04\tmp\gz_sync_stats.txt';
    cfg.gz_log_win       = '\\wsl.localhost\Ubuntu-22.04\tmp\px4_gz_collect.log';
    cfg.watcher_log_win  = '\\wsl.localhost\Ubuntu-22.04\tmp\gz_stats_watcher.log';
    cfg.arm_script_win   = fullfile(cfg.wsl_tmp_win, 'px4_auto_arm.sh');
    cfg.arm_log_file     = fullfile(cfg.project_dir, 'collector_logs', 'arm_status.log');
    cfg.flip_log_file    = fullfile(cfg.project_dir, 'collector_logs', 'flip_detection.log');
    cfg.gz_launch_cmd    = 'make px4_sitl gz_x500_payload';
    cfg.gz_headless      = read_collector_flag('py_gz_headless', false);   % true = PX4 'HEADLESS=1' (khong mo cua so Gazebo); auto_collect_uav_dataset_v<n>.py dat bien nay
    cfg.show_wsl_console = false;

    % Tu dong arm qua `px4-commander arm` (giu nguyen flight mode mac dinh)
    cfg.auto_arm_enabled   = true;
    cfg.arm_delay_s        = 0.30;   % Tre ngan sau StartFcn de Simulink vao trang thai running
    cfg.arm_retry_period_s = 0.80;   % Chu ky thu lai neu PX4 chua arm ngay
    cfg.arm_max_retries    = 15;     % So lan thu arm toi da
    cfg.arm_min_sim_time_s = 0.20;   % Cho model chay va nhan mau telemetry truoc khi arm
    cfg.telemetry_ready_timeout_s = 15.0;   % chap nhan DDS discovery cham; qua han -> huy episode
    % Khoi dau do telemetry (thay Scope): subsystem co Enable cua nhanh Subscribe /simulink/att, dau ra 1 = [roll; pitch; yaw] [rad].
    % Doc qua RuntimeObject nen KHONG can Scope nao trong model (co the xoa/tat het scope).
    cfg.telemetry_probe_block = 'SUBCRIBER TOPIC/Subsystem4';
    cfg.telemetry_nonzero_eps = 0.0;        % telemetry that: it nhat mot phan tu |x| > eps (0 = chua co du lieu PX4)
    cfg.flip_confirm_samples = 2;
    cfg.flip_monitor_start_timeout_s = 3.0;
    cfg.flip_monitor_miss_limit = 3;

    % Pham vi random tai treo
    cfg.mp_range         = read_collector_range('py_sdf_mp_range', [0.01, 0.80]); % [kg]
    cfg.L_range          = read_collector_range('py_sdf_L_range', [0.50, 1.00]); % [m]
    cfg.lx_range         = read_collector_range('py_sdf_lx_range', [-0.05, 0.05]); % [m]
    cfg.ly_range         = read_collector_range('py_sdf_ly_range', [-0.05, 0.05]); % [m]
    % Tron phan bo lech tam (mac dinh 0 = thuan tuy deu trong hop [lx_range] x [ly_range], hanh vi cu cua V1/V2):
    %   ecc_zero_frac : xac suat episode dong tam (|lx|,|ly| <= ecc_zero_half_m)
    cfg.ecc_zero_frac      = read_collector_scalar('py_ecc_zero_frac', 0.0);
    cfg.ecc_zero_half_m    = read_collector_scalar('py_ecc_zero_half_m', 0.005);   % [m]
    %   ecc_min_m     : > 0 -> only offsets with max(|lx|,|ly|) >= ecc_min_m (ring outside the training box; used by the V5 extrapolation test set). 0 = off.
    cfg.ecc_min_m          = read_collector_scalar('py_ecc_min_m', 0.0);           % [m]
    cfg.ecc_resample_max   = 1000;                                                 % draws before sample_hook_offset gives up (ring too thin for the box)
    cfg.lz_off           = 0.05;
    cfg.damping          = 0.0100;
    cfg.friction         = 0.0050;

    % Chu ky lay mau & yeu cau toi thieu >= 100 mau / quy dao
    cfg.Ts               = 1/50;         % 50 Hz (phai khop Ts trong Collect__InitParam_V<n>; se canh bao neu lech)
    cfg.log_Ts           = 1/125;        % 125 Hz (tan so xuat out.raw_log va out.val_log)
    cfg.min_samples      = 100;

    % Quy dao ngau nhien: khoang random hinh hoc (don vi Simulink: m, rad/s) va ti le tan dung gioi han dong hoc.
    % Gioi han tuyet doi lay tu Collect__InitParam_V<n>.m (v_max_xy, a_max_xy, vz_max_rls, az_max_rls, k_ts) sau khi
    % script duoc nap; chart quy dao co lai bien do neu dinh vuot gioi han (omega khong doi: T_traj la so nguyen vong).
    cfg.traj_R_range         = [2.0, 4.5];    % [m]     Ban kinh / bien do truc X
    cfg.traj_B_range         = [1.5, 4.0];    % [m]     Bien do truc Y (Figure-8 / Rect / Slalom / Multi-harmonic)
    cfg.traj_omega_range     = [0.25, 0.60];  % [rad/s] Tan so goc co so (thoi gian Simulink)
    cfg.traj_zamp_range      = [0.4, 1.5];    % [m]     Bien do bien thien do cao
    cfg.traj_min_duration_s  = 24.0;          % [s]     Thoi gian toi thieu giai doan quy dao (>= 2 vong khi omega lon)
    cfg.traj_frac_v_xy       = 0.75;          % ti le v_max_xy * k_ts duoc phep dung (van toc ngang, thoi gian Simulink)
    cfg.traj_frac_a_xy       = 0.50;          % ti le a_max_xy * k_ts^2 (gia toc ngang); ha tu 0.65 vi SMC thuan (khong feed-forward tai lech tam) de mat on dinh
    cfg.traj_frac_v_z        = 0.80;          % ti le vz_max_rls
    cfg.traj_frac_a_z        = 0.80;          % ti le az_max_rls
    cfg.traj_z_limits_use_k_ts = true;        % true: chart SMC Thrust chia vel_z_sp/k_ts, acc_z_sp/k_ts^2 (nhu SMC XY) -> gioi han z nhan k_ts, k_ts^2
    cfg.traj_vec_len_limits  = 20;            % traj_vec: 16 phan tu cu + 4 gioi han (V_XY, A_XY, V_Z, A_Z)
    cfg.traj_log_omega       = false;         % true: omega lay deu theo log (nhieu quy dao cham hon + mot so quy dao nhanh)
    cfg.traj_log_amp         = false;         % true: R, B lay deu theo log
    cfg.traj_swing_limit_deg = [];            % [min max] deg: moi episode rut dinh goc lac cho phep cua con lac tuyen tinh (traj_vec 21..23); [] = tat
    % Tuy chon V4 (profile 'fast'); gia tri mac dinh = hanh vi cu cua 'legacy' / 'hard':
    cfg.traj_takeoff_range   = [10.0, 10.0];  % [s]  t_takeoff (quintic len z_hover); [10 10] = co dinh nhu V1..V3
    cfg.traj_speed_px4_range = [];            % [m/s] toc do muc tieu theo thoi gian PX4; [] = tat (R, omega rut doc lap)
    cfg.traj_speed_log       = false;         % true: toc do rut log-deu; false: deu tuyen tinh (day phan bo ve phia nhanh)
    cfg.traj_acc_px4_range   = [];            % [m/s^2] gia toc muc tieu theo thoi gian PX4 (log-deu); R = v^2/a, omega_px4 = v/R
    cfg.traj_R_clip          = [2.5, 22.0];   % [m]  kep R sau khi tinh tu (v, a)
    cfg.traj_B_ratio_range   = [0.4, 1.0];    % B_y = R * ti le (kep trong traj_B_range)
    cfg.traj_fast_mix_hard_frac = 0.0;        % xac suat episode van rut (R, B, omega) kieu 'hard' thay vi theo (v, a) muc tieu
    cfg.traj_blend_s_per_mps = 0.0;           % [s/(m/s)] t_blend >= he so * v muc tieu: doan blend 2.5 s co dinh la rang buoc A_XY khien P95 toc do <~ 2 m/s (V1..V3)

    % Ho so quy dao: 'legacy' (V1, V2, mac dinh) hoac 'hard' (V3; auto_collect_uav_dataset_v3.py dat py_traj_profile).
    % 'hard': quy dao nhanh/manh hon (SMC co tich phan on dinh hon V2), omega toi 2.0 rad/s (PX4 ~1.25 rad/s, gan tan so con lac),
    % bien do R toi 20 m de dat toc do ~3 m/s PX4; dinh goc lac duoc chart quy dao chan theo mo hinh con lac tuyen tinh de khong lat.
    cfg.traj_profile = read_collector_text('py_traj_profile', 'legacy');
    switch cfg.traj_profile
        case 'legacy'
            % giu nguyen cac gia tri tren
        case 'hard'
            cfg.traj_R_range         = [3.0, 20.0];   % [m]
            cfg.traj_B_range         = [2.0, 14.0];   % [m]
            cfg.traj_omega_range     = [0.25, 2.0];   % [rad/s] (thoi gian Simulink)
            cfg.traj_log_omega       = true;
            cfg.traj_log_amp         = true;
            cfg.traj_frac_v_xy       = 0.90;
            cfg.traj_frac_a_xy       = 0.80;          % V2: 0.50 (SMC khong tich phan)
            cfg.traj_swing_limit_deg = [10.0, 50.0];  % [deg] dinh goc lac cua mo hinh con lac tuyen tinh (tracking ly tuong)
        case 'fast'
            % V4: nhu 'hard' nhung (i) toc do/gia toc PX4 muc tieu duoc rut truc tiep -> nhieu episode > 2 m/s voi tai it lac,
            % (ii) t_takeoff ngau nhien (toc do leo luc cat canh thay doi), (iii) 15 % episode giu kieu 'hard' (lac manh).
            cfg.traj_R_range         = [3.0, 20.0];   % [m]  (chi dung cho episode kieu 'hard')
            cfg.traj_B_range         = [2.0, 14.0];   % [m]
            cfg.traj_omega_range     = [0.25, 2.0];   % [rad/s] (thoi gian Simulink)
            cfg.traj_log_omega       = true;
            cfg.traj_log_amp         = true;
            cfg.traj_frac_v_xy       = 0.95;
            cfg.traj_frac_a_xy       = 0.85;
            cfg.traj_swing_limit_deg = [10.0, 50.0];
            cfg.traj_takeoff_range   = [6.5, 14.0];   % [s]  dinh van toc leo = 1.875 * z_hover / t_takeoff (thoi gian Simulink)
            cfg.traj_speed_px4_range = [1.6, 3.8];    % [m/s]  muc tieu dinh; P95 thuc ~0.75 x muc tieu (gioi han chart: 0.95 * v_max_xy = 3.8)
            cfg.traj_speed_log       = false;
            cfg.traj_acc_px4_range   = [0.5, 2.5];    % [m/s^2] (gioi han chart: 0.85 * a_max_xy = 2.55)
            cfg.traj_fast_mix_hard_frac = 0.15;
            cfg.traj_blend_s_per_mps = 1.5;           % do offline: share P95 > 2 m/s 0.35 -> 0.55 (proxy), > 3 m/s 0.04 -> 0.29
        otherwise
            error('[INIT] py_traj_profile phai la ''legacy'', ''hard'' hoac ''fast'' (dang = %s).', cfg.traj_profile);
    end
    cfg.max_tilt_deg     = 70.0;
    cfg.flip_tilt_deg    = cfg.max_tilt_deg;

    % Dieu kien DUNG mo phong khi ha canh (xu ly boi khoi Stop Simulation trong model)
    cfg.stop_h_factor    = 1.25;   % dung khi do cao drone h <= stop_h_factor * L
    cfg.stop_extra_s     = 25.0;   % StopTime an toan = t_total_sim + stop_extra_s (fallback)

    % Dong bo thoi gian
    cfg.gz_ready_timeout_s = 120;
    cfg.sync_period_s      = 0.20;
    cfg.sync_kp            = 0.40;
    cfg.max_sim_lead_s     = 0.50;
    cfg.pacing_min         = 0.05;
    cfg.pacing_max         = 2.00;
    % true  = P-controller adjusts PacingRate every sync_period_s from the Gazebo clock (9P read).
    % false = PacingRate stays at its initial value (A/B diagnostic of the 2026-12-11 flip wave);
    %         the timer still runs the flip monitor and the stop-grace cleanup.
    cfg.sync_pacing_enable = false;
    cfg.pacing_fixed_rate  = 0.70;   % PacingRate used when sync_pacing_enable = false (k about 1.4)
end

function ver = collect_model_version()
    % So phien ban n cua model dang mo co ten Collect__Quad_Pay_SMC_Adaptive_TCN_V<n>; NaN neu khong xac dinh duoc.
    ver = NaN;
    try
        tok = regexp(bdroot, '^Collect__Quad_Pay_SMC_Adaptive_TCN_V(\d+)$', 'tokens', 'once');
        if ~isempty(tok)
            ver = str2double(tok{1});
        end
    catch
    end
end

function name = default_dataset_name(ver)
    % V1 giu thu muc cu; cac phien ban sau ghi vao Dataset_Simulink_Auto_V<n> (khong tron du lieu giua cac mo hinh).
    if isnan(ver) || ver == 1
        name = 'Dataset_Simulink_Auto';
    else
        name = sprintf('Dataset_Simulink_Auto_V%d', ver);
    end
end

function name = default_param_name(ver)
    if isnan(ver)
        name = '';   % bao loi o publish_all_workspace_params neu khong co py_param_script
    else
        name = sprintf('Collect__InitParam_V%d.m', ver);
    end
end

function value = read_collector_text(variable_name, fallback)
    if evalin('base', sprintf('exist(''%s'', ''var'')', variable_name))
        value = evalin('base', variable_name);
        if ~(ischar(value) || isstring(value)) || strlength(string(value)) == 0
            error('[INIT] Bien %s phai la chuoi khong rong.', variable_name);
        end
        value = char(value);
    else
        value = fallback;
    end
end

function flag = read_collector_flag(variable_name, fallback)
    if evalin('base', sprintf('exist(''%s'', ''var'')', variable_name))
        value = evalin('base', variable_name);
        if ~(islogical(value) || isnumeric(value)) || ~isscalar(value) || ~isfinite(double(value))
            error('[INIT] Bien %s phai la logical/so vo huong (true/false).', variable_name);
        end
        flag = logical(value);
    else
        flag = fallback;
    end
end

function value = read_collector_scalar(variable_name, fallback)
    if evalin('base', sprintf('exist(''%s'', ''var'')', variable_name))
        value = evalin('base', variable_name);
        if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value)
            error('[INIT] Bien %s phai la so vo huong huu han.', variable_name);
        end
        value = double(value);
    else
        value = fallback;
    end
end

function [lx_val, ly_val] = sample_hook_offset(cfg)
    % Lech diem treo (lx, ly) [m]. ecc_zero_frac = 0 -> deu trong hop (hanh vi cu).
    u = rand();
    if u < cfg.ecc_zero_frac
        lx_val = cfg.ecc_zero_half_m * (2 * rand() - 1);
        ly_val = cfg.ecc_zero_half_m * (2 * rand() - 1);
        return;
    end
    for attempt = 1:cfg.ecc_resample_max
        lx_val = cfg.lx_range(1) + diff(cfg.lx_range) * rand();
        ly_val = cfg.ly_range(1) + diff(cfg.ly_range) * rand();
        if max(abs(lx_val), abs(ly_val)) >= cfg.ecc_min_m
            return;
        end
    end
    error('[INIT] sample_hook_offset: no offset with max(|lx|,|ly|) >= %.3f m inside lx_range x ly_range after %d draws.', cfg.ecc_min_m, cfg.ecc_resample_max);
end

function range = read_collector_range(variable_name, fallback)
    if evalin('base', sprintf('exist(''%s'', ''var'')', variable_name))
        range = evalin('base', variable_name);
        if ~isnumeric(range) || numel(range) ~= 2 || any(~isfinite(range(:))) || range(1) > range(2)
            error('[INIT] Khoang %s phai la vector [min, max] hop le.', variable_name);
        end
        range = double(range(:).');
    else
        range = fallback;
    end
end

% =========================================================================
% RANDOM THAM SO QUY DAO (DAM BAO >= 100 MAU / QUY DAO)
% =========================================================================
function tc = sample_random_trajectory_params(cfg)
    tc.seed       = randi([1, 1e6]);
    if evalin('base', 'exist(''py_forced_ob_type'', ''var'')')
    tc.ob_type = double(evalin('base', 'py_forced_ob_type'));
    else
        tc.ob_type = randi([1, 6]);
    end
    tc.t_takeoff  = uniform_in(cfg.traj_takeoff_range);   % [s] ([10 10] -> 10 s nhu cu)
    tc.t_hover    = 4.0;
    tc.t_blend    = 2.5;           % Thoi gian chuyen tiep muot C2 vao/ra quy dao [s]

    % Random tham so hinh hoc & dong hoc an toan cho UAV treo tai
    tc.z_hover    = -(8.0 + 4.0 * rand());       % [8.0, 12.0] m (NED: am la len cao)
    tc.yaw_target = (2*rand() - 1) * pi/3;       % [-60, +60] deg
    tc.R_xy       = draw_in(cfg.traj_R_range, cfg.traj_log_amp);        % Ban kinh / bien do truc X [m]
    tc.B_y        = draw_in(cfg.traj_B_range, cfg.traj_log_amp);        % Bien do truc Y [m]
    tc.omega      = draw_in(cfg.traj_omega_range, cfg.traj_log_omega);  % Tan so goc co so [rad/s]
    tc.v_target_px4 = NaN;                                              % toc do / gia toc muc tieu (PX4) cua episode kieu 'fast'; NaN = khong dung
    tc.a_target_px4 = NaN;
    if ~isempty(cfg.traj_speed_px4_range) && rand() >= cfg.traj_fast_mix_hard_frac
        % Rut (v, a) PX4 -> R = v^2/a, omega_px4 = v/R (= a/v khi R khong bi kep) -> omega Simulink = omega_px4 * k_ts.
        % Toc do PX4 = R * omega_sim / k_ts, gia toc PX4 = R * omega_sim^2 / k_ts^2 (setpoint chia k_ts, k_ts^2 trong SMC XY).
        k_ts_nom = read_script_scalar(cfg.param_script, 'k_ts');
        v_t = draw_in(cfg.traj_speed_px4_range, cfg.traj_speed_log);
        a_t = draw_in(cfg.traj_acc_px4_range, true);
        R_t = min(max(v_t^2 / a_t, cfg.traj_R_clip(1)), cfg.traj_R_clip(2));
        w_px4 = v_t / R_t;
        tc.R_xy   = R_t;
        tc.omega  = w_px4 * k_ts_nom;
        tc.B_y    = min(max(R_t * uniform_in(cfg.traj_B_ratio_range), cfg.traj_B_range(1)), cfg.traj_B_range(2));
        tc.v_target_px4 = v_t;
        tc.t_blend = max(tc.t_blend, cfg.traj_blend_s_per_mps * v_t);   % blend vao/ra quy dao du dai de gia toc blend nam trong A_XY
        tc.a_target_px4 = w_px4 * v_t;                                  % gia toc thuc sau khi kep R
    end
    tc.swing_limit_deg = NaN;                                           % dinh goc lac cho phep [deg]; NaN = tat
    if ~isempty(cfg.traj_swing_limit_deg)
        tc.swing_limit_deg = uniform_in(cfg.traj_swing_limit_deg);
    end
    tc.z_amp      = uniform_in(cfg.traj_zamp_range);   % Bien do bien thien do cao [m]
    tc.phase0     = 2 * pi * rand();             % Pha ban dau ngau nhien [rad]

    % Dam bao thoi gian bay quy dao luon tao ra >= 600 mau (vuot xa nguong 100 mau)
    % T_traj = so nguyen vong cua omega: quy dao khep kin, doan blend thoat khong phai keo setpoint ve goc.
    min_traj_dur  = max(cfg.traj_min_duration_s, (cfg.min_samples + 50) * cfg.Ts);
    one_lap_dur   = (2 * pi) / tc.omega;
    n_laps        = max(1, ceil(min_traj_dur / one_lap_dur));
    tc.T_traj     = n_laps * one_lap_dur;

    tc.t_land_wait = 2.0;
    tc.t_land      = 10.0;
    tc.t_disarm    = 2.0;
    tc.t_total_sim = tc.t_takeoff + tc.t_hover + tc.T_traj + ...
                     tc.t_land_wait + tc.t_land + tc.t_disarm;

    % Moc thoi gian bat dau pha ha canh (danh nghia): chi xet dieu kien do cao SAU moc nay,
    % tranh dung nham khi drone di qua do cao 1.25*L luc cat canh.
    % LUU Y: neu t trong Random_Trajectory_Generator tinh tu luc arm (cong them T_ARM_DELAY = 2.0 s),
    % hay dung tin hieu phase_land tu generator thay cho gate thoi gian, hoac cong them do tre do.
    tc.t_stop_gate = tc.t_takeoff + tc.t_hover + tc.T_traj + tc.t_land_wait;
end

function v = draw_in(range, use_log)
    if use_log
        v = exp(log(range(1)) + (log(range(2)) - log(range(1))) * rand());
    else
        v = uniform_in(range);
    end
end

function v = uniform_in(range)
    v = range(1) + (range(2) - range(1)) * rand();
end

function v = read_script_scalar(script_path, name)
    % Doc gia tri danh nghia cua `name = <so>;` trong file tham so (k_ts khong phu thuoc L nen doc truoc khi nap script).
    if isempty(script_path) || ~isfile(script_path)
        error('[INIT] Khong tim thay file tham so "%s" de doc %s.', script_path, name);
    end
    txt = fileread(script_path, 'Encoding', 'UTF-8');
    tok = regexp(txt, ['^\s*' name '\s*=\s*([0-9.eE+-]+)\s*;'], 'tokens', 'once', 'lineanchors');
    if isempty(tok)
        error('[INIT] Khong tim thay dong "%s = <so>;" trong %s.', name, script_path);
    end
    v = str2double(tok{1});
    if ~isfinite(v) || v <= 0
        error('[INIT] %s doc tu %s khong hop le (%s).', name, script_path, tok{1});
    end
end

function v = read_base_scalar(name)
    if ~evalin('base', sprintf('exist(''%s'', ''var'')', name))
        error('[INIT] Collect__InitParam_V<n>.m phai dinh nghia bien %s (dung cho gioi han quy dao).', name);
    end
    v = double(evalin('base', name));
    if ~isscalar(v) || ~isfinite(v) || v <= 0
        error('[INIT] Bien %s phai la so duong huu han (dang = %g).', name, v(1));
    end
end

% =========================================================================
% NAP THAM SO VAO BASE WORKSPACE CHO SIMULINK
% =========================================================================
function publish_all_workspace_params(mp_val, L_val, lx_val, ly_val, tc, cfg)
    % THU TU BAT BUOC (L duoc random trong callback, Collect__InitParam_V<n>.m co dong `l = L;`):
    %   (1) callback random L_val va dat bien L trong Base Workspace
    %   (2) eval script Collect__InitParam_V<n>.m trong Base Workspace
    % -> phi_rol, phi_pit, param(6)... trong Collect__InitParam_V<n> tu tinh theo L that, va moi
    %    he so/cong thuc chi nam o MOT cho (Collect__InitParam_V<n>.m), callback khong lap lai.
    % Collect__InitParam_V<n>.m KHONG co `clear all` va KHONG ghi model.sdf, nen InitFcn cua model co the chay lai an toan.
    script_path = cfg.param_script;
    if isempty(script_path) || ~isfile(script_path)
        error('[INIT] Khong tim thay file tham so thu thap (da thu: "%s"). Dat py_param_script hoac mo model Collect__Quad_Pay_SMC_Adaptive_TCN_V<n>.', script_path);
    end

    assignin('base', 'L', L_val);
    txt = fileread(script_path, 'Encoding', 'UTF-8');
    evalin('base', txt);

    % Kiem tra chong lech: L sau InitParam phai bang L random; Ts phai khop cfg.Ts
    l_chk = evalin('base', 'l');
    if abs(l_chk - L_val) > 1e-9
        error('[INIT] l sau Collect__InitParam_V<n> (%.6f) khac L random (%.6f).', l_chk, L_val);
    end
    Ts_val = evalin('base', 'Ts');
    if abs(Ts_val - cfg.Ts) > 1e-12
        warning('simulink_run_callbacks:TsMismatch', ...
            'Ts trong Collect__InitParam_V<n> (%.5f) khac cfg.Ts (%.5f) -> dem so mau/StopTime co the lech.', ...
            Ts_val, cfg.Ts);
    end
    mq_val = evalin('base', 'mq');

    % Slot 3 truoc day la t_arm; giu cho trong (=0) de khong doi bo cuc 16 phan tu
    traj_vec = [tc.ob_type, tc.seed, 0, tc.t_takeoff, tc.t_hover, ...
                tc.t_blend, tc.T_traj, tc.t_land_wait, tc.t_land, ...
                tc.z_hover, tc.yaw_target, tc.R_xy, tc.B_y, tc.omega, tc.z_amp, tc.phase0];

    % Gioi han dong hoc [V_XY, A_XY, V_Z, A_Z] theo don vi THOI GIAN SIMULINK (setpoint chia k_ts / k_ts^2 trong SMC XY,
    % nen gioi han PX4 v_max_xy, a_max_xy phai nhan k_ts, k_ts^2). Chart quy dao co bien do neu dinh vuot gioi han.
    if cfg.traj_vec_len_limits > numel(traj_vec)
        k_ts_val = read_base_scalar('k_ts');
        z_scale_v = 1.0;
        z_scale_a = 1.0;
        if cfg.traj_z_limits_use_k_ts
            z_scale_v = k_ts_val;
            z_scale_a = k_ts_val^2;
        end
        traj_lim = [cfg.traj_frac_v_xy * read_base_scalar('v_max_xy') * k_ts_val, ...
                    cfg.traj_frac_a_xy * read_base_scalar('a_max_xy') * k_ts_val^2, ...
                    cfg.traj_frac_v_z  * read_base_scalar('vz_max_rls') * z_scale_v, ...
                    cfg.traj_frac_a_z  * read_base_scalar('az_max_rls') * z_scale_a];
        traj_vec = [traj_vec, traj_lim];
        if isfinite(tc.swing_limit_deg)
            % 21..23: L [m], k_ts, dinh goc lac cho phep [rad] (chart quy dao co bien do theo mo hinh con lac tuyen tinh)
            traj_vec = [traj_vec, L_val, k_ts_val, deg2rad(tc.swing_limit_deg)];
            fprintf('[TRAJ] gioi han goc lac cua quy dao: %.1f deg (L = %.2f m, k_ts = %.2f)\n', tc.swing_limit_deg, L_val, k_ts_val);
        end
        fprintf('[TRAJ] ob_type=%d R=%.2f B=%.2f omega=%.3f z_amp=%.2f T_traj=%.1f | gioi han (Simulink) V_xy=%.2f A_xy=%.2f V_z=%.2f A_z=%.2f\n', ...
            tc.ob_type, tc.R_xy, tc.B_y, tc.omega, tc.z_amp, tc.T_traj, traj_lim);
    end

    % Chi cac bien KHONG co trong Collect__InitParam_V<n> (random theo phien + alias)
    extra = struct( ...
        'mp', mp_val, 'm_total', mq_val + mp_val, ...
        'L', L_val, 'm0', mq_val, 'm', mq_val, ...
        'lx', lx_val, 'ly', ly_val, ...
        'true_lx', lx_val, 'true_ly', ly_val, ...
        'ob_type', double(tc.ob_type), 'z_hover', tc.z_hover, ...
        'takeoff_s', tc.t_takeoff, 'traj_v_target', tc.v_target_px4, 'traj_a_target', tc.a_target_px4, ...
        'traj_vec', traj_vec ...
    );
    fn = fieldnames(extra);
    for i = 1:numel(fn)
        assignin('base', fn{i}, extra.(fn{i}));
    end

    % Bien phuc vu khoi Stop Simulation trong model:
    %   stop_cond = (t >= t_stop_gate  [hoac phase_land]) AND (h <= h_stop)
    %   h = -z_NED cua drone (lay tu trang thai that, KHONG phai setpoint)
    %   (neu muon tinh sat khoang cach tai-dat hon: h_stop = ... + cfg.lz_off)
    assignin('base', 'h_stop',      cfg.stop_h_factor * L_val);  % [m]
    assignin('base', 't_stop_gate', tc.t_stop_gate);             % [s]

    % StopTime chi con la moc AN TOAN (fallback); dieu kien dung chinh la h <= h_stop
    set_param(bdroot, 'StopTime', num2str(tc.t_total_sim + cfg.stop_extra_s, '%.2f'));
end

% =========================================================================
% HAU XU LY SAU KHI DUNG: LUU OUT.RAW_LOG & OUT.VAL_LOG RA CSV + TAT GAZEBO
% =========================================================================
function finalize_and_save_run(tmr_obj, ctx, cfg, procs)
    cleanup_obj = onCleanup(@() post_finalize_cleanup(tmr_obj, cfg, procs)); %#ok<NASGU>

    if ctx.flip_detected
        append_flip_log(cfg, sprintf('DATASET_REJECTED reason="live flip detected: %s"', ...
            ctx.flip_detail));
        fprintf(2, '[SAVE REJECT] Episode bi loai do drone bi lat: %s\n', ctx.flip_detail);
        return;
    end

    if ctx.flip_monitor_failed
        append_flip_log(cfg, sprintf('DATASET_REJECTED reason="flip monitor failed: %s"', ...
            ctx.flip_detail));
        fprintf(2, '[SAVE REJECT] Episode bi loai vi mat tin hieu giam sat lat: %s\n', ...
            ctx.flip_detail);
        return;
    end

    if ~ctx.is_armed
        reason = ctx.arm_failure_reason;
        if isempty(reason)
            reason = 'PX4 arm was not confirmed before simulation stopped';
        end
        append_arm_log(cfg, sprintf('DATASET_REJECTED reason="%s"', reason));
        fprintf(2, '[SAVE REJECT] Khong luu episode vi PX4 chua duoc xac nhan ARMED: %s\n', ...
            reason);
        return;
    end

    if ~evalin('base', 'exist(''out'', ''var'')')
        fprintf(2, '[SAVE WARN] Khong tim thay bien ''out'' trong Base Workspace.\n');
        return;
    end

    out_obj = evalin('base', 'out');
    try
        raw_ts = out_obj.get('raw_log');
        val_ts = out_obj.get('val_log');
    catch ME
        fprintf(2, '[SAVE WARN] Thieu raw_log hoac val_log trong out: %s\n', ME.message);
        return;
    end

    [t_raw, X_raw] = parse_sim_log(raw_ts, 23, cfg.log_Ts);
    [t_val, Y_val] = parse_sim_log(val_ts, 4, cfg.log_Ts);

    if isempty(X_raw) || isempty(Y_val)
        fprintf(2, '[SAVE WARN] Du lieu raw_log hoac val_log rong.\n');
        return;
    end

    if size(X_raw, 2) ~= 23 || size(Y_val, 2) ~= 4
        fprintf(2, '[SAVE REJECT] Sai so cot du lieu (raw_log: %d != 23, val_log: %d != 4).\n', ...
            size(X_raw, 2), size(Y_val, 2));
        return;
    end

    % Dong bo truc thoi gian (neu hai nhanh cung 125Hz va khop moc thoi gian se lay truc tiep)
    if numel(t_raw) ~= numel(t_val) || max(abs(t_raw - t_val)) > 1e-6
        t_start = max(t_raw(1), t_val(1));
        t_end   = min(t_raw(end), t_val(end));
        mask    = (t_raw >= t_start) & (t_raw <= t_end);
        time    = t_raw(mask);
        raw_log = X_raw(mask, :);
        val_log = interp1(t_val, Y_val, time, 'linear');
    else
        time    = t_raw;
        raw_log = X_raw;
        val_log = Y_val;
    end

    n_samples = size(raw_log, 1);
    if any(~isfinite(raw_log(:))) || any(~isfinite(val_log(:)))
        fprintf(2, '[SAVE REJECT] Du lieu raw_log/val_log co NaN hoac Inf.\n');
        return;
    end

    tilt_deg = rad2deg(raw_log(:, 10:11));
    max_tilt = max(abs(tilt_deg), [], 'all');
    flip_sample = find(any(abs(tilt_deg) >= cfg.max_tilt_deg, 2), 1, 'first');
    if ~isempty(flip_sample)
        flip_time = time(flip_sample);
        flip_roll = tilt_deg(flip_sample, 1);
        flip_pitch = tilt_deg(flip_sample, 2);
        flip_msg = sprintf( ...
            'ob_type=%d t=%.3f s roll=%.1f deg pitch=%.1f deg threshold=%.1f deg', ...
            ctx.traj_cfg.ob_type, flip_time, flip_roll, flip_pitch, cfg.max_tilt_deg);
        append_flip_log(cfg, flip_msg);
        fprintf(2, '[FLIP DETECTED] %s. Episode bi loai; se thu lai o phien tiep theo.\n', ...
            flip_msg);
        return;
    end

    if n_samples < cfg.min_samples
        fprintf(2, '[SAVE REJECT] Mau khong dat chuan (N=%d, max_tilt=%.1f deg).\n', n_samples, max_tilt);
        return;
    end

    out_dir = fullfile(cfg.save_root, sprintf('ob_type_%02d', ctx.traj_cfg.ob_type));
    if ~isfolder(out_dir)
        mkdir(out_dir);
    end

    ts_str   = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    base_fn  = sprintf('traj_ob%02d_%s_mp%.3f_L%.3f_N%d', ...
        ctx.traj_cfg.ob_type, ts_str, ctx.mp_true, ctx.L_true, n_samples);
    csv_path = fullfile(out_dir, [base_fn '.csv']);

    col_names = { ...
        'time', ...
        'pos_x', 'pos_y', 'pos_z', ...
        'vel_x', 'vel_y', 'vel_z', ...
        'acc_x', 'acc_y', 'acc_z', ...
        'att_roll', 'att_pitch', 'att_yaw', ...
        'rate_p', 'rate_q', 'rate_r', ...
        'sp_roll', 'sp_pitch', 'sp_yaw', ...
        'tau_x', 'tau_y', 'tau_z', ...
        'u1N', 'mp_hat', ...
        'true_mp', 'true_l', 'true_lx', 'true_ly', ...
        'val_alpha', 'val_beta', 'val_d_alpha', 'val_d_beta' ...
    };

    true_cols = repmat([ctx.mp_true, ctx.L_true, ctx.lx_true, ctx.ly_true], n_samples, 1);
    csv_data  = [time(:), raw_log, true_cols, val_log];
    T = array2table(csv_data, 'VariableNames', col_names);
    writetable(T, csv_path);

    fprintf('[SAVE OK] Da luu %d mau (%d x %d) -> %s\n', ...
        n_samples, size(csv_data, 1), size(csv_data, 2), csv_path);
end

function post_finalize_cleanup(tmr_obj, cfg, procs)
    try
        cleanup_wsl_processes(cfg, procs);
    catch
    end
    if ~isempty(tmr_obj) && isvalid(tmr_obj)
        try
            stop(tmr_obj);
            delete(tmr_obj);
        catch
        end
    end
end

function [t_vec, mat] = parse_sim_log(sig, expected_cols, default_Ts)
    if nargin < 3 || isempty(default_Ts)
        default_Ts = 1/125;
    end

    if isa(sig, 'timeseries')
        t_vec = double(sig.Time(:));
        D     = double(sig.Data);
    elseif isstruct(sig) && isfield(sig, 'signals')
        t_vec = double(sig.time(:));
        D     = double(sig.signals.values);
    else
        t_vec = [];
        D     = double(sig);
    end

    if ndims(D) == 3
        D = reshape(permute(D, [3, 1, 2]), size(D, 3), []);
    elseif size(D, 1) == expected_cols && size(D, 2) ~= expected_cols
        D = D.';
    end
    mat = D;
    if isempty(t_vec)
        t_vec = (0:size(mat, 1)-1).' * default_Ts;
    end
end

% =========================================================================
% TIEN ICH QUAN LY WSL2 GAZEBO / PX4, WATCHER & AUTO-ARM
% =========================================================================
function procs = launch_wsl_gazebo_and_watcher(cfg)
    wsl_tmp = cfg.wsl_tmp_win;
    if ~isfolder(wsl_tmp)
        % Danh thuc WSL2 neu distro dang o trang thai ngu
        system(sprintf('wsl.exe -d %s -- true', cfg.wsl_distro));
    end

    % HEADLESS=1: PX4 chi chay gz server (khong cua so Gazebo); 'unset' de khong thua huong tu moi truong WSL
    if cfg.gz_headless
        gz_headless_line = 'export HEADLESS=1';
    else
        gz_headless_line = 'unset HEADLESS';
    end

    % Script khoi chay PX4 + Gazebo trong 1 Process Group (PGID) rieng biet
    % de khi don dep co the kill tron cay tien trinh con (make/cmake/px4/gz)
    sh_lines = { ...
        '#!/usr/bin/env bash', ...
        'export DISPLAY="${DISPLAY:-:0}"', ...
        'export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"', ...
        'export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/mnt/wslg/runtime-dir}"', ...
        'export QT_X11_NO_MITSHM=1', ...
        'export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA', ...
        gz_headless_line, ...
        'PGID=$(ps -o pgid= -p $$ 2>/dev/null | tr -d '' '')', ...
        'echo "${PGID:-$$}" > /tmp/px4_gz_collect.pgid', ...
        sprintf('cd %s && exec %s', cfg.px4_dir_wsl, cfg.gz_launch_cmd) ...
    };
    if ~write_lf(fullfile(wsl_tmp, 'run_px4_gz_collect.sh'), [strjoin(sh_lines, newline), newline])
        error('[INIT] Khong the ghi /tmp/run_px4_gz_collect.sh trong WSL.');
    end

    % Chuan bi san script gui `commander arm` & xac thuc ARMED trong WSL
    if ~write_px4_arm_script(cfg)
        error('[INIT] Khong the ghi /tmp/px4_auto_arm.sh trong WSL.');
    end

    % Watcher ghi PGID va bat SIGTERM/SIGINT de dong tien trinh con "gz topic"
    py_lines = { ...
        '#!/usr/bin/env python3', ...
        'import os, re, signal, subprocess, sys, time', ...
        'OUT = "/tmp/gz_sync_stats.txt"', ...
        'TMP = OUT + ".tmp"', ...
        'with open("/tmp/gz_stats_watcher.pgid", "w") as f:', ...
        '    f.write(f"{os.getpgrp()}\n")', ...
        'child_proc = None', ...
        'stop_req = False', ...
        'def handle_sig(signum, frame):', ...
        '    global stop_req, child_proc', ...
        '    stop_req = True', ...
        '    if child_proc is not None and child_proc.poll() is None:', ...
        '        try: child_proc.terminate()', ...
        '        except Exception: pass', ...
        '    sys.exit(0)', ...
        'signal.signal(signal.SIGTERM, handle_sig)', ...
        'signal.signal(signal.SIGINT, handle_sig)', ...
        'try:', ...
        '    topic = ""', ...
        '    while not topic and not stop_req:', ...
        '        try:', ...
        '            out = subprocess.check_output(["gz", "topic", "-l"], text=True, timeout=4)', ...
        '            for l in out.splitlines():', ...
        '                if l.strip().endswith("/stats"):', ...
        '                    topic = l.strip()', ...
        '                    break', ...
        '        except Exception:', ...
        '            pass', ...
        '        if not topic and not stop_req:', ...
        '            time.sleep(0.4)', ...
        '    if stop_req or not topic:', ...
        '        sys.exit(0)', ...
        '    print(f"topic = {topic}", flush=True)', ...
        '    child_proc = subprocess.Popen(["gz", "topic", "-e", "-t", topic], stdout=subprocess.PIPE, text=True, bufsize=1)', ...
        '    seen = set(); blk = ""; sec = 0; nsec = 0; rtf = 1.0; paused = 0', ...
        '    for raw in child_proc.stdout:', ...
        '        if stop_req: break', ...
        '        s = raw.strip()', ...
        '        if not s: continue', ...
        '        if not raw[0].isspace():', ...
        '            if s == "}": blk = ""; continue', ...
        '            k = re.split(r"[\s:{]", s, 1)[0]', ...
        '            if k in seen:', ...
        '                with open(TMP, "w") as f: f.write(f"{sec+nsec*1e-9:.6f},{rtf:.6f},{paused}\n")', ...
        '                os.replace(TMP, OUT); seen = set(); sec = 0; nsec = 0; paused = 0', ...
        '            seen.add(k); blk = k if s.endswith("{") else ""', ...
        '            if k == "paused": paused = 1 if "true" in s.lower() else 0', ...
        '            elif k == "real_time_factor":', ...
        '                m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s.split(":", 1)[-1])', ...
        '                if m: rtf = float(m.group(0))', ...
        '        elif blk == "sim_time":', ...
        '            m = re.search(r"[-+]?\d+", s)', ...
        '            if m and s.startswith("sec:"): sec = int(m.group(0))', ...
        '            elif m and s.startswith("nsec:"): nsec = int(m.group(0))', ...
        'finally:', ...
        '    if child_proc is not None and child_proc.poll() is None:', ...
        '        try:', ...
        '            child_proc.terminate()', ...
        '            child_proc.wait(timeout=1.0)', ...
        '        except Exception:', ...
        '            try: child_proc.kill()', ...
        '            except Exception: pass' ...
    };
    if ~write_lf(fullfile(wsl_tmp, 'gz_stats_watcher.py'), [strjoin(py_lines, newline), newline])
        error('[INIT] Khong the ghi /tmp/gz_stats_watcher.py trong WSL.');
    end

    % Khoi chay bang "setsid -w" de co lap PGID nhung van giu tien trinh wsl.exe
    % cho cho den khi con ket thuc (tranh WSL2 tu kill tien trinh nen).
    procs = struct();
    procs.px4 = start_wsl_background_host( ...
        'chmod +x /tmp/run_px4_gz_collect.sh && exec setsid -w /tmp/run_px4_gz_collect.sh > /tmp/px4_gz_collect.log 2>&1', ...
        cfg, cfg.show_wsl_console);
    procs.watcher = start_wsl_background_host( ...
        'exec setsid -w python3 -u /tmp/gz_stats_watcher.py > /tmp/gz_stats_watcher.log 2>&1', ...
        cfg, false);
end

function ok = write_px4_arm_script(cfg)
    % Script WSL: ket noi dung socket cua tien trinh px4 dang chay,
    % chi gui duy nhat `px4-commander arm` (KHONG chuyen flight mode),
    % va chi tra ve ma 0 khi xac thuc duoc arming_state == 2 (ARMED).
    arm_sh_lines = { ...
        '#!/usr/bin/env bash', ...
        'set -u', ...
        sprintf('PX4_DIR=$(eval echo %s)', cfg.px4_dir_wsl), ...
        'PX4_BIN="${PX4_DIR}/build/px4_sitl_default/bin"', ...
        'CMD_BIN="${PX4_BIN}/px4-commander"', ...
        'LST_BIN="${PX4_BIN}/px4-listener"', ...
        'if [ ! -x "$CMD_BIN" ]; then', ...
        '    echo "ARM_ERR=missing_commander_bin:$CMD_BIN"', ...
        '    exit 2', ...
        'fi', ...
        'PX4_PID=$(pgrep -n -x px4 2>/dev/null || pgrep -n -f ''bin/px4([[:space:]]|$)'' 2>/dev/null || true)', ...
        'if [ -z "$PX4_PID" ]; then', ...
        '    echo "ARM_ERR=px4_not_running"', ...
        '    exit 3', ...
        'fi', ...
        'PX4_CWD=$(readlink -f "/proc/${PX4_PID}/cwd" 2>/dev/null || true)', ...
        'if [ -n "$PX4_CWD" ] && [ -d "$PX4_CWD" ]; then', ...
        '    cd "$PX4_CWD" || true', ...
        'elif [ -d "${PX4_DIR}/build/px4_sitl_default/rootfs" ]; then', ...
        '    cd "${PX4_DIR}/build/px4_sitl_default/rootfs" || true', ...
        'fi', ...
        'check_armed() {', ...
        '    local out=""', ...
        '    if [ -x "$LST_BIN" ]; then', ...
        '        out=$(timeout 3 "$LST_BIN" vehicle_status -n 1 2>/dev/null || true)', ...
        '        if echo "$out" | grep -Eq ''arming_state:[[:space:]]*2([^0-9]|$)''; then', ...
        '            return 0', ...
        '        fi', ...
        '    fi', ...
        '    out=$(timeout 3 "$CMD_BIN" status 2>/dev/null || true)', ...
        '    if echo "$out" | grep -Eqi ''arming[[:space:]_]*state:[[:space:]]*ARMED''; then', ...
        '        return 0', ...
        '    fi', ...
        '    return 1', ...
        '}', ...
        'if check_armed; then', ...
        '    echo "ARM_STATUS=ARMED_ALREADY"', ...
        '    exit 0', ...
        'fi', ...
        'CMD_OUT=$(timeout 3 "$CMD_BIN" arm 2>&1 || true)', ...
        'sleep 0.35', ...
        'if check_armed; then', ...
        '    echo "ARM_STATUS=ARMED"', ...
        '    exit 0', ...
        'fi', ...
        'sleep 0.35', ...
        'if check_armed; then', ...
        '    echo "ARM_STATUS=ARMED"', ...
        '    exit 0', ...
        'fi', ...
        'echo "ARM_STATUS=NOT_ARMED"', ...
        'if [ -n "$CMD_OUT" ]; then', ...
        '    echo "CMD_OUT=${CMD_OUT}"', ...
        'fi', ...
        'exit 1' ...
    };
    ok = write_lf(cfg.arm_script_win, [strjoin(arm_sh_lines, newline), newline]);
end

function [armed_ok, detail_msg] = arm_px4_via_commander(cfg)
    armed_ok   = false;
    detail_msg = '';

    if ~isfile(cfg.arm_script_win)
        if ~write_px4_arm_script(cfg)
            detail_msg = 'Khong the tao /tmp/px4_auto_arm.sh trong WSL';
            return;
        end
    end

    [status, out_txt] = system(sprintf('wsl.exe -d %s -- bash /tmp/px4_auto_arm.sh', cfg.wsl_distro));
    clean_out = strtrim(regexprep(out_txt, '[\r\n]+', ' | '));

    if status == 0 && contains(out_txt, 'ARM_STATUS=ARMED')
        armed_ok   = true;
        detail_msg = clean_out;
        return;
    end

    if isempty(clean_out)
        detail_msg = sprintf('exit_code=%d (khong co output)', status);
    else
        detail_msg = clean_out;
    end
end

function verify_telemetry_probe(model_name, probe_block)
    % Chi kiem tra khoi dau do ton tai (khong sua model, khong them Scope).
    if getSimulinkBlockHandle([model_name '/' probe_block]) < 0
        error('[INIT] Khong tim thay khoi dau do telemetry "%s" trong model %s.', probe_block, model_name);
    end
end

function [ok, sample, detail] = read_probe_output(model_name, probe_block)
    % Doc dau ra 1 cua khoi dau do dang chay qua RuntimeObject (khong can Scope).
    ok = false;
    sample = [];
    detail = 'probe has not produced a sample yet';
    try
        probe_runtime = get_param([model_name '/' probe_block], 'RuntimeObject');
        if isempty(probe_runtime)
            return;
        end
        sample = probe_runtime.OutputPort(1).Data;
    catch ME
        detail = sprintf('Cannot read %s runtime output: %s', probe_block, ME.message);
        return;
    end
    if isempty(sample)
        return;
    end
    if ~(isnumeric(sample) || islogical(sample)) || any(~isfinite(double(sample(:))))
        detail = sprintf('%s output is not finite numeric telemetry', probe_block);
        return;
    end
    sample = double(sample(:));
    ok = true;
    detail = sprintf('%s output readable', probe_block);
end

function [ready, roll_deg, pitch_deg, detail] = read_flip_attitude(model_name, probe_block)
    ready = false;
    roll_deg = NaN;
    pitch_deg = NaN;
    [ok, sample, detail] = read_probe_output(model_name, probe_block);
    if ~ok
        return;
    end
    if numel(sample) < 2
        detail = sprintf('%s attitude signal has fewer than two axes', probe_block);
        return;
    end
    roll_deg = rad2deg(sample(1));
    pitch_deg = rad2deg(sample(2));
    ready = true;
    detail = sprintf('%s provides roll/pitch telemetry', probe_block);
end

function [ready, detail] = probe_has_telemetry(model_name, probe_block, nonzero_eps)
    % Telemetry da toi Simulink khi dau ra khoi dau do doc duoc, huu han va khac 0 (0 = chua co du lieu PX4).
    ready = false;
    [ok, sample, detail] = read_probe_output(model_name, probe_block);
    if ~ok
        return;
    end
    if ~any(abs(sample) > nonzero_eps)
        detail = sprintf('%s output is still all zero (no PX4 attitude received yet)', probe_block);
        return;
    end
    ready = true;
    detail = sprintf('%s received PX4 attitude %s', probe_block, mat2str(sample.', 4));
end

function append_arm_log(cfg, message)
    append_status_log(cfg.arm_log_file, 'ARM', message);
end

function append_flip_log(cfg, message)
    append_status_log(cfg.flip_log_file, 'FLIP', message);
end

function append_status_log(log_path, event, message)
    log_dir = fileparts(log_path);
    if ~isfolder(log_dir)
        [created, mkdir_msg] = mkdir(log_dir);
        if ~created
            fprintf(2, '[STATUS LOG ERROR] Cannot create log directory: %s\n', mkdir_msg);
            return;
        end
    end

    [fid, open_msg] = fopen(log_path, 'a');
    if fid < 0
        fprintf(2, '[STATUS LOG ERROR] Cannot open %s: %s\n', log_path, open_msg);
        return;
    end
    file_cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
    fprintf(fid, '%s [%s] %s\n', ...
        char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss.SSS')), event, message);
end

function proc = start_wsl_background_host(bash_cmd, cfg, show_console)
    escaped_cmd = strrep(bash_cmd, '"', '\"');
    args = sprintf('-d %s -- bash -lc "%s"', cfg.wsl_distro, escaped_cmd);

    psi = System.Diagnostics.ProcessStartInfo('wsl.exe', args);
    if show_console
        psi.UseShellExecute = true;
        psi.CreateNoWindow  = false;
    else
        psi.UseShellExecute = false;
        psi.CreateNoWindow  = true;
    end
    proc = System.Diagnostics.Process.Start(psi);

    % Luu Windows PID ngay lap tuc de van kill duoc sau Ctrl+C hoac clear functions
    if ~isempty(proc)
        try
            record_win_pid(cfg.win_pid_file, double(proc.Id));
        catch
        end
    end
end

function [ok, rtf_init, gz_t0, msg] = wait_for_gz_px4_ready(cfg, procs)
    ok = false; rtf_init = 1.0; gz_t0 = 0.0;
    t0 = tic; px4_ok = false; gz_ok = false; startup_logged = false; prev_t = -1;
    fail_reason = 'Timeout';

    while toc(t0) < cfg.gz_ready_timeout_s
        pause(0.4);

        % Kiem tra som neu tien trinh PX4/Gazebo da thoat bat thuong
        if ~px4_ok && ~isempty(procs) && isfield(procs, 'px4') && ~isempty(procs.px4)
            try
                if procs.px4.HasExited
                    fail_reason = sprintf('Tien trinh PX4/Gazebo thoat som (exit code = %d)', procs.px4.ExitCode);
                    break;
                end
            catch
            end
        end

        % Cho NGHIEM NGAT 'Ready for takeoff!' (khong thoat som theo 'Startup script returned successfully')
        if ~px4_ok && isfile(cfg.gz_log_win)
            try
                txt = fileread(cfg.gz_log_win);
                if ~startup_logged && contains(txt, 'Startup script returned successfully')
                    startup_logged = true;
                    fprintf('[INIT] PX4 da chay xong startup script, dang cho EKF2/preflight bao ''Ready for takeoff!''...\n');
                end
                if contains(txt, 'Ready for takeoff!')
                    px4_ok = true;
                    fprintf('[INIT] Da nhan duoc ''Ready for takeoff!'' tu PX4 (sau %.1fs).\n', toc(t0));
                end
            catch
            end
        end

        [has_gz, gt, gr, gp] = read_gz_stats(cfg.gz_stats_win);
        if has_gz && ~gp
            if prev_t < 0
                prev_t = gt;
            elseif gt > prev_t + 1e-4
                gz_ok = true; gz_t0 = gt;
                if isfinite(gr) && gr > 0.05 && gr < 10.0, rtf_init = gr; end
            end
        end

        if px4_ok && gz_ok
            pause(1.5);
            [~, gz_t0, rtf_now, ~] = read_gz_stats(cfg.gz_stats_win);
            if isfinite(rtf_now) && rtf_now > 0.05, rtf_init = rtf_now; end
            ok = true; msg = 'OK';
            return;
        end
    end

    % Thu thap log chi tiet TRUOC khi cleanup xoa mat file tam
    px4_tail = read_log_tail(cfg.gz_log_win, 15);
    w_tail   = read_log_tail(cfg.watcher_log_win, 5);
    msg = sprintf('%s (px4_ok=%d, gz_ok=%d)\n--- px4_gz_collect.log (tail) ---\n%s\n--- gz_stats_watcher.log ---\n%s', ...
        fail_reason, px4_ok, gz_ok, px4_tail, w_tail);
end

function out_txt = read_commander_log_tail(fpath, max_lines)
    if ~isfile(fpath)
        out_txt = '<file log khong ton tai>';
        return;
    end
    try
        lines = splitlines(strtrim(fileread(fpath)));
        cmd_lines = lines(contains(lower(lines), 'commander') | contains(lower(lines), 'arm'));
        if isempty(cmd_lines)
            out_txt = read_log_tail(fpath, max_lines);
            return;
        end
        n0 = max(1, numel(cmd_lines) - max_lines + 1);
        out_txt = strjoin(cmd_lines(n0:end), newline);
    catch ME
        out_txt = sprintf('<khong doc duoc log: %s>', ME.message);
    end
end

function out_txt = read_log_tail(fpath, max_lines)
    if ~isfile(fpath)
        out_txt = '<file khong ton tai>';
        return;
    end
    try
        raw = fileread(fpath);
        lines = splitlines(strtrim(raw));
        if isempty(lines) || (numel(lines) == 1 && isempty(lines{1}))
            out_txt = '<file rong>';
            return;
        end
        n0 = max(1, numel(lines) - max_lines + 1);
        out_txt = strjoin(lines(n0:end), newline);
    catch ME
        out_txt = sprintf('<khong doc duoc log: %s>', ME.message);
    end
end

function [has_gz, sim_t, rtf, paused] = read_gz_stats(fpath)
    has_gz = false; sim_t = NaN; rtf = NaN; paused = false;
    if ~isfile(fpath), return; end
    try
        v = sscanf(strtrim(fileread(fpath)), '%f,%f,%f');
        if numel(v) >= 3 && all(isfinite(v(1:3)))
            sim_t = v(1); rtf = v(2); paused = (v(3) ~= 0); has_gz = true;
        end
    catch
    end
end

function procs = cleanup_wsl_processes(cfg, procs)
    if nargin < 2
        procs = [];
    end

    % 1. Diet tron cay tien trinh trong WSL theo PGID + fallback pkill an toan
    %    (KHONG dung cham MicroXRCEAgent / ros_gz_bridge / px4_matlab_bridge)
    cleanup_sh_lines = { ...
        '#!/usr/bin/env bash', ...
        'SELF_PGID=$(ps -o pgid= -p $$ 2>/dev/null | tr -d '' '')', ...
        'PAT=''[g]z_stats_watcher|[r]un_px4_gz_collect|[m]ake px4_[s]itl|[s]itl_run|[b]in/px4([[:space:]]|$)|[g]z sim|[g]z-sim|[r]uby.*gz|[g]z topic -e -t .*/stats''', ...
        'send_pgid_sig() {', ...
        '    local sig="$1"; local f="$2"', ...
        '    if [ -f "$f" ]; then', ...
        '        local pgid', ...
        '        pgid=$(tr -dc ''0-9'' < "$f")', ...
        '        if [ -n "$pgid" ] && [ "$pgid" -gt 1 ] && [ "$pgid" != "$SELF_PGID" ]; then', ...
        '            kill "-$sig" -- "-$pgid" 2>/dev/null || true', ...
        '        fi', ...
        '    fi', ...
        '}', ...
        'any_alive() {', ...
        '    if pgrep -f "$PAT" >/dev/null 2>&1; then return 0; fi', ...
        '    for f in /tmp/px4_gz_collect.pgid /tmp/gz_stats_watcher.pgid; do', ...
        '        if [ -f "$f" ]; then', ...
        '            local pgid', ...
        '            pgid=$(tr -dc ''0-9'' < "$f")', ...
        '            if [ -n "$pgid" ] && [ "$pgid" -gt 1 ] && [ "$pgid" != "$SELF_PGID" ]; then', ...
        '                if kill -0 -- "-$pgid" 2>/dev/null; then return 0; fi', ...
        '            fi', ...
        '        fi', ...
        '    done', ...
        '    return 1', ...
        '}', ...
        'send_pgid_sig TERM /tmp/px4_gz_collect.pgid', ...
        'send_pgid_sig TERM /tmp/gz_stats_watcher.pgid', ...
        'pkill -TERM -f "$PAT" 2>/dev/null || true', ...
        'for _ in 1 2 3 4 5 6 7 8 9 10; do', ...
        '    any_alive || break', ...
        '    sleep 0.2', ...
        'done', ...
        'if any_alive; then', ...
        '    send_pgid_sig KILL /tmp/px4_gz_collect.pgid', ...
        '    send_pgid_sig KILL /tmp/gz_stats_watcher.pgid', ...
        '    pkill -KILL -f "$PAT" 2>/dev/null || true', ...
        '    for _ in 1 2 3 4 5 6 7 8 9 10; do', ...
        '        any_alive || break', ...
        '        sleep 0.2', ...
        '    done', ...
        'fi', ...
        'rm -f /tmp/gz_sync_stats.txt /tmp/gz_sync_stats.txt.tmp /tmp/px4_gz_collect.log /tmp/gz_stats_watcher.log /tmp/px4_gz_collect.pgid /tmp/gz_stats_watcher.pgid /tmp/px4_auto_arm.sh /tmp/px4_lock-* 2>/dev/null || true', ...
        'exit 0' ...
    };

    ran_script = false;
    if isfolder(cfg.wsl_tmp_win)
        cleanup_path = fullfile(cfg.wsl_tmp_win, 'cleanup_px4_gz_collect.sh');
        if write_lf(cleanup_path, [strjoin(cleanup_sh_lines, newline), newline])
            system(sprintf('wsl.exe -d %s -- bash /tmp/cleanup_px4_gz_collect.sh', cfg.wsl_distro));
            ran_script = true;
        end
    end

    if ~ran_script
        pat = '[g]z_stats_watcher|[r]un_px4_gz_collect|[m]ake px4_[s]itl|[s]itl_run|[b]in/px4|[g]z sim|[g]z-sim|[r]uby.*gz';
        cmd = sprintf('wsl.exe -d %s -- bash -lc "pkill -TERM -f ''%s'' 2>/dev/null; sleep 1; pkill -KILL -f ''%s'' 2>/dev/null; rm -f /tmp/gz_sync_stats.txt /tmp/px4_gz_collect.log /tmp/gz_stats_watcher.log /tmp/px4_gz_collect.pgid /tmp/gz_stats_watcher.pgid /tmp/px4_auto_arm.sh /tmp/px4_lock-*; true"', ...
            cfg.wsl_distro, pat, pat);
        system(cmd);
    end

    % 2. Dong va giai phong cac host process wsl.exe dang duoc theo doi
    if isstruct(procs)
        fn = fieldnames(procs);
        for i = 1:numel(fn)
            p = procs.(fn{i});
            if ~isempty(p)
                try
                    if ~p.HasExited
                        p.Kill();
                        p.WaitForExit(1500);
                    end
                    p.Dispose();
                catch
                end
            end
        end
    end
    procs = [];

    % 3. Diet not cac wsl.exe mo coi theo file PID (phong truong hop clear all/Ctrl+C)
    kill_persisted_win_pids(cfg.win_pid_file);
end

function record_win_pid(pid_file, pid_val)
    fid = fopen(pid_file, 'a');
    if fid > 0
        fprintf(fid, '%d\n', round(pid_val));
        fclose(fid);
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
        pid = int32(pids(i));
        if pid <= 0
            continue;
        end
        try
            p = System.Diagnostics.Process.GetProcessById(pid);
            % Chi kill neu dung la wsl.exe de khong dung nham PID da duoc tai su dung
            if ~p.HasExited && strcmpi(char(p.ProcessName), 'wsl')
                p.Kill();
                p.WaitForExit(1500);
            end
            p.Dispose();
        catch
            % Tien trinh da ket thuc truoc do
        end
    end

    try
        delete(pid_file);
    catch
    end
end

function stop_pipeline_timers(include_post_stop)
    if include_post_stop
        names = {'SimulinkGzSyncTimer', 'SimulinkInitGuardTimer', 'SimulinkAutoArmTimer', 'SimulinkPostStopSaver'};
    else
        names = {'SimulinkGzSyncTimer', 'SimulinkInitGuardTimer', 'SimulinkAutoArmTimer'};
    end
    stop_named_timers(names);
end

function stop_named_timers(names)
    for i = 1:numel(names)
        tmrs = timerfindall('Name', names{i});
        for k = 1:numel(tmrs)
            if isvalid(tmrs(k))
                try
                    stop(tmrs(k));
                catch
                end
                try
                    delete(tmrs(k));
                catch
                end
            end
        end
    end
end

function ok = write_lf(fpath, txt)
    ok = false;
    fid = fopen(fpath, 'wb');
    if fid > 0
        fwrite(fid, strrep(txt, sprintf('\r\n'), sprintf('\n')), 'char');
        fclose(fid);
        ok = true;
    end
end