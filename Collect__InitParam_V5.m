%% Collect__InitParam_V5.m - parameter file of the DATA-COLLECTION model Collect__Quad_Pay_SMC_Adaptive_TCN_V5.slx (SMC attitude WITH integral action and the flown sliding gain, for TCN V5)
% V5 = Collect__InitParam_V3.m + the attitude gains of the flown model after campaign E14-E16 (InitParam_v2.m, 2026-12-18):
%   att_lam_scale = 2.7 multiplies lambda only (lambda = 70.2), k = 15.2 (V3 had 15), ki = 8, Phi = att_phi_fixed = 11.15 for EVERY rope length
%   (as InitParam_v2.m after 2026-12-19). The first V5 plan used Phi = 0.95*26/sqrt(g/l) per episode; flights at l = 0.5 m then showed a sustained
%   8-9 Hz pitch limit cycle (tau_y 5-20 Hz rms 1.3-1.9 N.m, rate_q 2-3 rad/s) because lambda/Phi reached 12.6; with Phi = 11.15 the same flights are quiet
%   (tau_y 0.02-0.03 N.m, rate_q 0.04-0.06 rad/s). A per-rope Phi would therefore put chattering episodes into the training data.
% Same other parameters/values as InitParam_v2.m (flight model), with three differences that the collection pipeline needs:
%   1. No `clear all`: simulink_run_callbacks('init') defines L, mp, lx, ly, trajectory variables in the base workspace
%      and runs this script; the model InitFcn may run it again, so it must be idempotent and must not clear them.
%   2. `l = L;` (random rope length of the episode, set by simulink_run_callbacks) instead of a literal.
%   3. No model.sdf writer: the callback already wrote the SDF with the random (L, mp, lx, ly); a second write would overwrite it.
% Keep it in the project root (MATLAB path). Training/preprocess_dataset_v3.py reads mq, Ixx, Iyy, Izz, g from this file.
if ~exist('L', 'var')
    error('Collect__InitParam_V5:noL', 'Define the rope length L [m] in the base workspace first (simulink_run_callbacks init does it).');
end
k_ts = 1.6;

%% Thông số vật lý của x500
mq      = 2.075;                % [kg] Tổng khối lượng UAV danh định (base + 4 rotors + gimbal)
l       = L;                    % [m] Chiều dài dây treo tải (random theo từng episode, do simulink_run_callbacks đặt)
g       = 9.81;                 % [m/s^2]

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
% Payload mass and hook offset (entries 2..5) are NOT declared to any controller (no eccentric-payload compensation).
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
% =============== x_500 ===============
% k_rol     = 4;       lamda_rol = 15;    phi_rol = 5;
% k_pit     = 4;       lamda_pit = 15;    phi_pit = 5;
% k_yaw     = 1.5;     lamda_yaw = 10;    phi_yaw = 3;

% ========== x_500_payload ============
% att_lam_scale multiplies lambda ONLY; Phi is a fixed value (same as InitParam_v2.m), independent of the rope length. 1.0 = the V3/V4 collection gains.
att_lam_scale = 2.7;
att_phi_fixed = 11.15;    % [rad/s] boundary layer of the roll/pitch SMC; do not make it depend on l (see header)
k_rol     = 15.2;     lamda_rol = 26*att_lam_scale;    phi_rol = att_phi_fixed;
k_pit     = 15.2;     lamda_pit = 26*att_lam_scale;    phi_pit = att_phi_fixed;
k_yaw     = 1;        lamda_yaw = 2;     phi_yaw = 6;

tau_rol_max_n = 0.8;
tau_pit_max_n = 0.8;
tau_yaw_max_n = 0.15;

% surface s = de + k*e + ki*int(e); ki = column 8 [1/s^2, PX4 seconds], same values as the flown model (InitParam_v3.m)
att_ki_rol = 8;
att_ki_pit = 8;
att_ki_yaw = 0;

att_param = [k_rol, lamda_rol, phi_rol, rate_max_rol, tau_rol_max_n, tau_xy_max, 1,          att_ki_rol;
             k_pit, lamda_pit, phi_pit, rate_max_pit, tau_pit_max_n, tau_xy_max, 1,          att_ki_pit;
             k_yaw, lamda_yaw, phi_yaw, rate_max_yaw, tau_yaw_max_n, tau_z_max,  yaw_weight, att_ki_yaw];

%% Cổng bù TCN (tcn_comp_gate) - cộng tau_comp của TCN vào tau_raw của SMC att
% Các biến riêng của cổng:
tcn_comp_enable  = 1;       % 0: tắt bù | 1: bật bù
tcn_gain_max     = 0.9;     % hệ số bù tối đa (0..1); bắt đầu thấp rồi nâng dần
tcn_ramp_up_s    = 5.0;     % [s]  thời gian tăng hệ số từ 0 lên tcn_gain_max
tcn_ramp_down_s  = 0.2;     % [s]  thời gian hạ về 0 khi mất điều kiện (nhanh)
tcn_tau_comp_max = 1.25;    % [N.m] kẹp tau_comp trước khi cộng (= DEPLOYMENT_TAU_MAX_NM của mô hình)
tcn_stale_s      = 0.05;    % [s]  watchdog: tcn_t_in cũ hơn ngưỡng này thì coi TCN đã chết
tcn_sign_xy      = [-1 1];  % dấu nhân vào tau_comp [x, y] trước khi cộng (+1 hoặc -1); kiểm chứng qua bay thử 2208/2213: x đảo dấu, y giữ

tcn_comp_cfg = [tcn_comp_enable, tcn_gain_max, tcn_ramp_up_s, tcn_ramp_down_s, tcn_tau_comp_max, tcn_stale_s, ...
                tau_xy_max, tau_z_max, tau_yaw_max_n, tcn_sign_xy];   % 1x11, đưa vào cổng cfg của tcn_comp_gate

%% Tham số SMC Position - Cấp độ 1 (Ma trận 3x6: [k, lambda, Phi, v_max, a_max, eta])
v_max_xy = 4.0;     % [m/s]
v_max_z  = 2.0;     % [m/s]
a_max_xy = 3.0;     % [m/s^2] (MPC_ACC_HOR_MAX)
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
tilt_max   = 0.25;      % [rad] (~14.3 độ; nếu muốn đúng 20 độ thì đặt deg2rad(20) = 0.349)
reg_min    = 1.0;       % Regressor tối thiểu
Ts         = 1/50;      % Chu kỳ lấy mẫu (50 Hz)
err_clip   = 1.5;       % Kẹp sai số tối đa (N). Biến RLS thành Ramp-up khi nằm trên đất
vz_max_rls = 1.0;       % Khóa nếu leo/hạ quá nhanh (> 1.0 m/s)
az_max_rls = 2.0;       % Khóa nếu gia tốc Z quá gắt (> 2.0 m/s^2)

% Mảng cfg gọn gàng 11 phần tử
rls_cfg = [lam, lamF, P0, mp_max, tau_m, tilt_max, reg_min, Ts, err_clip, vz_max_rls, az_max_rls];
