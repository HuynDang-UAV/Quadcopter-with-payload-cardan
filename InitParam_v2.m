clear all; clc;

k_ts = 1.6;
%% Thông số vật lý của x500
mq      = 2.075;                % [kg]  Tổng khối lượng UAV (base + 4 rotors + gimbal)
l       = 2.00;                 % [m]   Chiều dài dây treo tải
g       = 9.81;                 % [m/s^2]
sdf_mp       = 0.8;             % [kg]  khoi luong tai 
sdf_lx       = 0.10;           % [m]   lech diem treo theo X   (E19: 0.14 cho o lech tam, 0.0 cho o dong tam)
sdf_ly       = 0.10;           % [m]   lech diem treo theo Y   (E19: giong sdf_lx)
sdf_lz_off   = 0.05;            % [m]   lech diem treo theo Z
sdf_damping  = 0.0100;          % [N.m.s/rad] giam chan khop treo 
sdf_friction = 0.0050;          % [N.m] ma sat khop treo

% Moment quán tính của Quadcopter
Ixx     = 0.0227;   % [kg.m^2]
Iyy     = 0.0227;   % [kg.m^2]
Izz     = 0.0420;   % [kg.m^2]

%% Thông số Động cơ (Theo chuẩn PX4 / SDF)
n_rotors = 4;
b_coef   = 1.52e-05;
w_max    = 1000.0;
w_min    = 150.0;
mot_del  = 0.0125;

% Cập nhật mảng param (kích thước 15x1)
param   = [mq; 0.0; 0.0; 0.0; 0.0; l; g; Ixx; Iyy; Izz; n_rotors; b_coef; w_max; w_min; mot_del];

%% Hệ số chuẩn hoá [-1, 1]
F_max_rotor = b_coef * (w_max^2);
T_max       = n_rotors * F_max_rotor;
norm_scale  = 1;
tau_xy_max  = norm_scale * 2 * F_max_rotor * 0.174;
tau_z_max   = norm_scale * 2 * F_max_rotor * 0.018;

%% Tham số PX4 (mc_att_control)
rate_max_rol = deg2rad(220);
rate_max_pit = deg2rad(220);
rate_max_yaw = deg2rad(200);
yaw_weight   = 0.4;

%% Tham số SMC Attitude
% H-lambda (2026-12-17, claude_tool/att_loop_offline.py): J*lambda = 0.59 N.m is the largest hook moment the sliding term can hold (offset 0.075 m at mp 0.8).
% att_lam_scale multiplies lambda ONLY; Phi stays at its formula value for lambda = 26 (scaling Phi together with lambda removes the benefit). 1.0 = flown baseline.
att_lam_scale = 2.7;
k_rol     = 15.2;       lamda_rol = 26*att_lam_scale;    phi_rol = 11.15;
k_pit     = 15.2;       lamda_pit = 26*att_lam_scale;    phi_pit = 11.15;
% Yaw (2026-12-29): the old gains 1 / 2 / 6 gave 0.007 N.m at most (error clipped at 0.5 rad); an off-centre hook turned the drone away from the
% yaw set-point (up to 113 deg in log 20261229_1214). All flights up to 20261229_1220 used k_yaw = 1, lamda_yaw = 2.
k_yaw     = 2;        lamda_yaw = 9;     phi_yaw = 6;

tau_rol_max_n = 0.8;
tau_pit_max_n = 0.8;
tau_yaw_max_n = 0.15;

% surface s = de + k*e + ki*int(e)
att_ki_rol = 8;
att_ki_pit = 8;
att_ki_yaw = 0;

att_param = [k_rol, lamda_rol, phi_rol, rate_max_rol, tau_rol_max_n, tau_xy_max, 1,          att_ki_rol;
             k_pit, lamda_pit, phi_pit, rate_max_pit, tau_pit_max_n, tau_xy_max, 1,          att_ki_pit;
             k_yaw, lamda_yaw, phi_yaw, rate_max_yaw, tau_yaw_max_n, tau_z_max,  yaw_weight, att_ki_yaw];

%% Cổng bù TCN (tcn_comp_gate) - cộng tau_comp của TCN vào tau_raw của SMC att
% 1: tcn_v2 (tcn_node.py + tcn_deploy)
% 2: tcn_v2d (tcn_node_v2d.py)
% 3: tcn_v3 (tcn_node_v3.py)
% 4: gru_v1 (gru_node_v1.py)
% 5: tcn_v2_fast (tcn_node_v2fast.py + tcn_deploy; node hold/fade shortened, gate ramp = tcn_ramp_up_fast_s)
% 6: tcn_v3a (tcn_node_v3a.py + tcn_deploy_v3a; V3 recipe retrained on Dataset_Simulink_Auto_V3, started with --no_gate)
% 7: tcn_v3a_fast (tcn_node_v3afast.py + tcn_deploy_v3a; node hold/fade shortened, gate ramp = tcn_ramp_up_fast_s, --no_gate)
% code 9 = tcn_v4 (tcn_node_v4.py + tcn_deploy_v4)
% code 10 = tcn_v4_sched (tcn_node_v4sched.py + tcn_deploy_v4; output scale 1 until the payload is free (altitude > L + 0.15 m) and the vertical motion is quiet (|az| < 0.5, |vz| < 0.5 for 2 s), then down to 0.5/0.9 over 6 s, back to 1 if |az| > 1; REQUIRES tcn_gain_max = 0.9; gate ramp = tcn_ramp_up_fast_s)
% code 11 = gru_v2 (gru_node_v2.py + gru_deploy_v2; equal-MAC stateful GRU counterpart of TCN v4; hold/fade shortened, gate ramp = tcn_ramp_up_fast_s, --no_gate)
% code 12 = gru_v2_sched (gru_node_v2sched.py + gru_deploy_v2; the code-10 altitude schedule on the GRU v2 output; tcn_gain_max = 0.9 set automatically)
% code 13 = gru_v2b_sched (gru_node_v2bsched.py + gru_deploy_v2b_large; matched-recipe GRU, same schedule as code 10)
% code 14 = tcn_v5_sched (tcn_node_v5sched.py + tcn_deploy_v5; V4 architecture retrained on Collect V5, offsets up to +-0.10 m, physics-consistency loss W_PHYS 0.5; same schedule as code 10)
% code 15 = tcn_v5np_sched (tcn_node_v5npsched.py + tcn_deploy_v5_nophys; as code 14 but trained with W_PHYS 0, the ablation partner)
% code 16 = tcn_v5_lp_sched (tcn_node_v5lpsched.py; code 14 + 2 s low-pass on the output after the take-off boost)
% code 17 = tcn_v5s_sched (tcn_node_v5ssched.py; V5 bundle, deployed torque = static hook moment r_hat x Tz only (no lz term, no residual), low-pass after the boost; schedule 0.9 -> 0.5)
% code 18 = tcn_v5sr (tcn_node_v5srsched.py; code 17 + total-torque input rebuilt in the node, constant delivered gain 0.65; REQUIRES tcn_gain_max = 0.9 and tcn_sign_xy = [-1 1])
% code 19 = tcn_v5srg (tcn_node_v5srgsched.py; code 18 + plausibility envelope: output <= 1.6 x low-passed measured total torque + 0.08 N.m; same requirements as 18)
% code 20 = tcn_v5srgf (tcn_node_v5srgfsched.py; code 19 + 0.2 s low-pass on the output during the boost phase, against the 7-9 Hz climb vibration; same requirements as 18)
% code 21 = tcn_v5srgb (tcn_node_v5srgbsched.py; code 19 + 2nd-order Butterworth low-pass during the boost phase + delivered gain per axis start -> end, set below; same requirements as 18)
% Ghi chu tieng Viet cho cac ma moi (2026-12-20):
%   16 = V5 + loc thong thap 2 s sau pha cat canh (E18; da bay, nhung bay nham ramp 5 s).
%   17 = V5 "tinh": chi ap mo-men moc tinh r_hat x Tz (bo so hang lz*T_ngang va phan du dong), loc 2 s sau cat canh, lich 0.9 -> 0.5.
%   18 = nhu 17 + node tu dung lai mo-men tong (tau_raw + dau*0.9*dau_ra) lam dau vao, he so giao co dinh 0.65.
%   19 = nhu 18 + 'vo hop ly': dau ra khong duoc vuot 1.6 x mo-men tong do duoc (loc 1 s) + 0.08 N.m (chan r_hat nhay sai o dong tam, E19).
% E19 (bay xen ke 17, 18, 17, 18 ..., 5 chuyen moi ma moi o):
%   o 1: sdf_lx = sdf_ly = 0.14, l = 2.00 | o 2: sdf_lx = sdf_ly = 0.0, l = 2.00 | sdf_mp = 0.8 | tcn_comp_enable = 1
%   chi doi tcn_model_select (17 <-> 18) giua cac chuyen; ramp 1 s va tcn_gain_max 0.9 duoc dat tu dong ben duoi.
tcn_model_select = 21;

% Các biến riêng của cổng:
tcn_comp_enable  = 1;       % 0: tắt bù | 1: bật bù  (E19: phai la 1)
tcn_gain_max     = 0.9;     % hệ số bù tối đa (0..1). Mã 16-21: GIỮ 0.9, node dùng số này để tính lại moment tổng
% ---- CHỈ mã 21: chỉnh hệ số bù ở đây, thứ tự [roll pitch], khoảng 0..1.2 (mã 18-20 luôn là 0.65, không đọc các biến này) ----
tcn_gain_start_xy = [0.75 0.75];  % hệ số bù lúc cất cánh (đến khi tải rời đất và độ cao đã êm)
tcn_gain_end_xy   = [0.65 0.65];  % hệ số bù khi đã ổn định (chuyển dần trong 6 s)
tcn_boost_lp_hz   = 3.0;          % [Hz] tần số cắt bộ lọc bậc 2 lúc cất cánh; 0 = không lọc (như mã 19)
tcn_ramp_up_s    = 5.0;     % [s]  thời gian tăng hệ số từ 0 lên tcn_gain_max
tcn_ramp_up_fast_s = 1.0;   % [s]  ramp used instead for the codes listed on the next line (fast start-up, hypothesis H6)
if any(tcn_model_select == [5 7 9 10 11 12 13 14 15 16 17 18 19 20 21]), tcn_ramp_up_s = tcn_ramp_up_fast_s; end
tcn_gain_sched_boost = 0.9; % must equal BOOST_GAIN of tcn_node_v4sched.py; codes 10 and 12-19 always use it (the node scales the output down to 0.5 in steady flight)
if any(tcn_model_select == [10 12 13 14 15 16 17 18 19 20 21]), tcn_gain_max = tcn_gain_sched_boost; end
tcn_ramp_down_s  = 0.2;     % [s]  thời gian hạ về 0 khi mất điều kiện (nhanh)
tcn_tau_comp_max = 1.25;    % [N.m] kẹp tau_comp trước khi cộng (= DEPLOYMENT_TAU_MAX_NM của mô hình)
tcn_stale_s      = 0.05;    % [s]  watchdog: tcn_t_in cũ hơn ngưỡng này thì coi TCN đã chết
tcn_sign_xy      = [-1 1];  % dấu nhân vào tau_comp [x, y] trước khi cộng (+1 hoặc -1); kiểm chứng qua bay thử 2208/2213: x đảo dấu, y giữ

tcn_comp_cfg = [tcn_comp_enable, tcn_gain_max, tcn_ramp_up_s, tcn_ramp_down_s, tcn_tau_comp_max, tcn_stale_s, ...
                tau_xy_max, tau_z_max, tau_yaw_max_n, tcn_sign_xy];   % 1x11, đưa vào cổng cfg của tcn_comp_gate

% Kiem tra cho cac ma 16-18: node tinh mo-men da ap bang tcn_gain_max * dau_ra * tcn_sign_xy, nen ba gia tri nay phai dung nhu node gia dinh.
if any(tcn_model_select == [16 17 18 19 20 21])
    if abs(tcn_gain_max - 0.9) > 1e-9 || any(tcn_sign_xy ~= [-1 1]) || abs(tcn_ramp_up_s - tcn_ramp_up_fast_s) > 1e-9
        error('InitParam_v2:v5sConfig', 'Ma %d can tcn_gain_max = 0.9, tcn_sign_xy = [-1 1], ramp %.1f s (dang: %.2f, [%g %g], %.1f s).', ...
            tcn_model_select, tcn_ramp_up_fast_s, tcn_gain_max, tcn_sign_xy(1), tcn_sign_xy(2), tcn_ramp_up_s);
    end
    if tcn_comp_enable ~= 1
        warning('InitParam_v2:tcnOff', 'tcn_model_select = %d nhung tcn_comp_enable = 0: chuyen bay nay la nhanh TCN TAT.', tcn_model_select);
    end
    fprintf('[InitParam] TCN ma %d | gain %.2f | ramp %.1f s | sign [%g %g] | bu %s | L %.2f | lx %.3f ly %.3f\n', tcn_model_select, ...
        tcn_gain_max, tcn_ramp_up_s, tcn_sign_xy(1), tcn_sign_xy(2), mat2str(tcn_comp_enable == 1), l, sdf_lx, sdf_ly);
end
if tcn_model_select == 21
    if numel(tcn_gain_start_xy) ~= 2 || numel(tcn_gain_end_xy) ~= 2 || ~all([tcn_gain_start_xy(:); tcn_gain_end_xy(:)] >= 0 & [tcn_gain_start_xy(:); tcn_gain_end_xy(:)] <= 1.2)
        error('InitParam_v2:gainXY', 'tcn_gain_start_xy va tcn_gain_end_xy phai la [roll pitch], moi so trong khoang 0..1.2.');
    end
    if ~isscalar(tcn_boost_lp_hz) || ~(tcn_boost_lp_hz == 0 || (tcn_boost_lp_hz >= 0.5 && tcn_boost_lp_hz <= 20))
        error('InitParam_v2:boostLp', 'tcn_boost_lp_hz phai la 0 (khong loc) hoac trong khoang 0.5..20 Hz.');
    end
    fprintf('[InitParam] Ma 21: he so bu [roll pitch] cat canh [%g %g] -> on dinh [%g %g] | loc cat canh %g Hz\n', ...
        tcn_gain_start_xy(1), tcn_gain_start_xy(2), tcn_gain_end_xy(1), tcn_gain_end_xy(2), tcn_boost_lp_hz);
end

%% Tham số SMC Position - Cấp độ 1 (Ma trận 3x6: [k, lambda, Phi, v_max, a_max, eta])
v_max_xy = 4.0;     % [m/s]
v_max_z  = 2.0;     % [m/s]
a_max_xy = 3.0;     % [m/s^2] (MPC_ACC_HOR_MAX). H-tilt 2026-12-17 (2.0 / 1.8) cho đỉnh cất cánh CAO hơn và đổi cả quỹ đạo + tốc độ leo; giữ 3.0
a_max_z  = 3.0;     % [m/s^2] (MPC_ACC_UP/DOWN_MAX)

k_x   = 1.5;        lamda_x = 2.5;      phi_x = 6;      eta_x = 0.01;     % 1.5 2.5 6    
k_y   = 1.5;        lamda_y = 2.5;      phi_y = 6;      eta_y = 0.01;             

% Trục Z
k_z   = 2.0;        lamda_z = 4;      phi_z = 2;      eta_z = 0.0;

% Tổng hợp ma trận pos_param (3x6)
pos_param = [k_x, lamda_x, phi_x, v_max_xy, a_max_xy, eta_x;
             k_y, lamda_y, phi_y, v_max_xy, a_max_xy, eta_y;
             k_z, lamda_z, phi_z, v_max_z,  a_max_z,  eta_z];

%% Tham số RLS (ROBUST VERSION - HOVER THRUST ESTIMATOR)
lam        = 10.0;      % Tần số lọc tín hiệu đầu vào H(s) [rad/s]
lamF       = 0.998;     % Hệ số quên (Tăng lên 0.998 để học chắc chắn hơn)
P0         = 4.0;       % Ma trận P khởi tạo (giảm nhẹ để tránh nhảy lố)
mp_max     = 1.01;       % Ngưỡng tải tối đa (Payload max) [kg]
tau_m      = 0.25;      % LPF làm mịn kết quả mp_hat (0.25s)
tilt_max   = 0.25;      % [rad] CHỈ là ngưỡng 'tư thế ổn định' của RLS mp_hat (cfg(6) của chart RLS), KHÔNG giới hạn setpoint nghiêng; đổi nó làm đổi mp_hat (đầu vào TCN). Giữ 0.25
reg_min    = 1.0;       % Regressor tối thiểu
Ts         = 1/50;      % Chu kỳ lấy mẫu (50 Hz)
err_clip   = 1.5;       % Kẹp sai số tối đa (N). Biến RLS thành Ramp-up khi nằm trên đất
vz_max_rls = 1.0;       % Khóa nếu leo/hạ quá nhanh (> 1.0 m/s)
az_max_rls = 2.0;       % Khóa nếu gia tốc Z quá gắt (> 2.0 m/s^2)

% Mảng cfg gọn gàng 11 phần tử
rls_cfg = [lam, lamF, P0, mp_max, tau_m, tilt_max, reg_min, Ts, err_clip, vz_max_rls, az_max_rls];

%% Gazebo payload model.sdf - nhap tay (khong can mo model.sdf de sua)
sdf_manual_enable = true;       % false nếu muốn giữ nguyên model.sdf
sdf_path     = '\\wsl.localhost\Ubuntu-22.04\home\drone\PX4-Autopilot\Tools\simulation\gz\models\x500_payload\model.sdf';

if sdf_manual_enable && ~isappdata(0, 'x500_collector_active')
    if isempty(which('update_x500_payload_sdf'))
        addpath(fileparts(mfilename('fullpath')));
    end
    try
        [sdf_ok, sdf_m_eff] = update_x500_payload_sdf(l, sdf_mp, sdf_path, sdf_lx, sdf_ly, sdf_lz_off, sdf_damping, sdf_friction);
        if sdf_ok
            fprintf('[InitParam] model.sdf da ghi: mp = %.4f kg | L = %.4f m | lx = %.4f m | ly = %.4f m -> khoi dong lai PX4 SITL/Gazebo de ap dung\n', ...
                sdf_m_eff, l, sdf_lx, sdf_ly);
        end
    catch sdf_err
        warning('InitParam_v2:sdfWrite', 'model.sdf CHUA duoc cap nhat: %s', sdf_err.message);
    end
    if sdf_mp > mp_max
        warning('InitParam_v2:mpAboveRls', 'sdf_mp = %.3f kg vuot mp_max = %.3f kg cua RLS -> mp_hat se bi chan.', sdf_mp, mp_max);
    end
    sdf_lxy_train_max = 0.07;                                  % [m] old models (codes 1-13: trained to +-0.05, flown to 0.07)
    if any(tcn_model_select == [14 15 16 17 18 19 20 21]), sdf_lxy_train_max = 0.10; end   % V5 models: Collect V5 box |lx|,|ly| <= 0.10
    if l < 0.5 || l > 2.0 || sdf_mp < 0.001 || sdf_mp > 1.01 || abs(sdf_lx) > sdf_lxy_train_max || abs(sdf_ly) > sdf_lxy_train_max
        warning('InitParam_v2:outOfTrainingRange', ...
            'Thong so tai (L=%.2f, mp=%.3f, lx=%.3f, ly=%.3f) nam NGOAI khoang huan luyen (L 0.5-2.0, mp 0.001-0.8, |lx|,|ly| <= %.2f): TCN co the suy dien kem.', ...
            l, sdf_mp, sdf_lx, sdf_ly, sdf_lxy_train_max);
    end
end