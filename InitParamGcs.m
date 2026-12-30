% InitParamGcs.m - parameters of the ground-station flight model Quad_Pay_SMC_Adaptive_TCN_GCS.slx (InitFcn: InitParamGcs; tcn_run_callback('init','gcs')).
% The controller values are those of InitParam_v2.m (final configuration of chapter 4). The app writes the payload and speed values of its window to
% Ground_Station/config.json; this file reads them at every start of the model.
clear all; clc;

%% ===================== NGƯỜI DÙNG CHỈNH Ở ĐÂY =====================
use_app_values = true;          % true: lấy L, khối lượng tải, lx, ly và giới hạn gia tốc từ app | false: dùng đúng các số bên dưới
l            = 2.00;            % [m]   chiều dài dây treo            (0.5 .. 4)
sdf_mp       = 0.80;            % [kg]  khối lượng tải                (0.01 .. 1)
sdf_lx       = 0.10;            % [m]   lệch điểm treo theo trục x    (-0.15 .. 0.15)
sdf_ly       = 0.10;            % [m]   lệch điểm treo theo trục y    (-0.15 .. 0.15)
kin_a_xy     = 3.0;             % [m/s^2] gia tốc ngang lớn nhất của quỹ đạo và của cần lái (app: mục Động học)
kin_a_z      = 1.2;             % [m/s^2] gia tốc lên xuống lớn nhất

%% Giá trị do app đặt
gcs_dir      = fullfile(fileparts(mfilename('fullpath')), 'Ground_Station');
gcs_set_file = fullfile(gcs_dir, 'config.json');           % app ghi, file này đọc
gcs_use_file = fullfile(gcs_dir, 'Logs', 'gcs_applied.json'); % file này ghi: các số đang dùng, app đọc để báo "đã áp dụng"
gcs_table    = {'tai_treo', 'L', 0.5, 4;  'tai_treo', 'mp', 0.01, 1;  'tai_treo', 'lx', -0.15, 0.15;  'tai_treo', 'ly', -0.15, 0.15; ...
                'dong_hoc', 'a_xy', 0.2, inf;  'dong_hoc', 'a_z', 0.2, inf;  'can_lai', 'stick_acc', 0.2, inf};     % nhóm, tên, nhỏ nhất, lớn nhất
if use_app_values && isfile(gcs_set_file)
    gcs_s = jsondecode(fileread(gcs_set_file));
    gcs_v = [l sdf_mp sdf_lx sdf_ly kin_a_xy kin_a_z 0];
    for gcs_i = 1:size(gcs_table, 1)
        [gcs_g, gcs_n, gcs_lo, gcs_hi] = gcs_table{gcs_i, :};
        if ~isfield(gcs_s, gcs_g) || ~isfield(gcs_s.(gcs_g), gcs_n)
            error('InitParamGcs:missing', 'config.json thiếu số "%s" trong nhóm "%s".', gcs_n, gcs_g);
        end
        gcs_x = gcs_s.(gcs_g).(gcs_n);
        if ~isnumeric(gcs_x) || ~isscalar(gcs_x) || ~(gcs_x >= gcs_lo - 1e-9 && gcs_x <= gcs_hi + 1e-9)
            error('InitParamGcs:range', 'config.json: %s phải là một số trong khoảng %g .. %g.', gcs_n, gcs_lo, gcs_hi);
        end
        gcs_v(gcs_i) = gcs_x;
    end
    l = gcs_v(1);  sdf_mp = gcs_v(2);  sdf_lx = gcs_v(3);  sdf_ly = gcs_v(4);  kin_a_z = gcs_v(6);
    kin_a_xy = max(gcs_v(5), gcs_v(7));                    % cần lái và quỹ đạo dùng chung giới hạn của SMC vị trí
    clear gcs_table gcs_s gcs_v gcs_i gcs_x gcs_g gcs_n gcs_lo gcs_hi
    fprintf('[InitParamGcs] Tham số lấy từ app (Ground_Station/config.json).\n');
else
    fprintf('[InitParamGcs] Tham số lấy từ InitParamGcs.m.\n');
end

%% Thông số vật lý của x500
k_ts    = 1.6;                  % giây PX4 / giây Simulink giả định (GCS Controller dùng giá trị đo được do gateway gửi)
mq      = 2.075;                % [kg]
g       = 9.81;                 % [m/s^2]
Ixx     = 0.0227;               % [kg.m^2]
Iyy     = 0.0227;
Izz     = 0.0420;
sdf_lz_off   = 0.05;            % [m]   lệch điểm treo theo trục z
sdf_damping  = 0.0100;          % [N.m.s/rad] giảm chấn khớp treo
sdf_friction = 0.0050;          % [N.m] ma sát khớp treo

%% Động cơ (theo SDF của PX4)
n_rotors = 4;
b_coef   = 1.52e-05;
w_max    = 1000.0;
w_min    = 150.0;
mot_del  = 0.0125;
param    = [mq; 0.0; 0.0; 0.0; 0.0; l; g; Ixx; Iyy; Izz; n_rotors; b_coef; w_max; w_min; mot_del];

%% Hệ số chuẩn hoá [-1, 1]
F_max_rotor = b_coef * (w_max^2);
T_max       = n_rotors * F_max_rotor;
norm_scale  = 1;
tau_xy_max  = norm_scale * 2 * F_max_rotor * 0.174;
tau_z_max   = norm_scale * 2 * F_max_rotor * 0.018;

%% SMC tư thế: s = de + k*e + ki*int(e)
rate_max_rol = deg2rad(220);
rate_max_pit = deg2rad(220);
rate_max_yaw = deg2rad(200);
yaw_weight   = 0.4;
att_lam_scale = 2.7;            % chỉ nhân lambda, giữ nguyên Phi
k_rol     = 15.2;     lamda_rol = 26*att_lam_scale;    phi_rol = 11.15;
k_pit     = 15.2;     lamda_pit = 26*att_lam_scale;    phi_pit = 11.15;
k_yaw     = 2;        lamda_yaw = 9;                   phi_yaw = 6;
tau_rol_max_n = 0.8;
tau_pit_max_n = 0.8;
tau_yaw_max_n = 0.15;
att_ki_rol = 8;
att_ki_pit = 8;
att_ki_yaw = 0;
att_param = [k_rol, lamda_rol, phi_rol, rate_max_rol, tau_rol_max_n, tau_xy_max, 1,          att_ki_rol;
             k_pit, lamda_pit, phi_pit, rate_max_pit, tau_pit_max_n, tau_xy_max, 1,          att_ki_pit;
             k_yaw, lamda_yaw, phi_yaw, rate_max_yaw, tau_yaw_max_n, tau_z_max,  yaw_weight, att_ki_yaw];

%% Mạng TCN và cổng bù (cấu hình cuối của chương 4: mã 21 tcn_v5srgb)
tcn_model_select  = 21;
tcn_comp_enable   = 1;          % 0: tắt bù | 1: bật bù
tcn_gain_max      = 0.9;        % giữ 0.9: node dùng số này để tính lại moment tổng
tcn_gain_start_xy = [0.75 0.75];% [roll pitch] hệ số bù lúc cất cánh (0 .. 1.2)
tcn_gain_end_xy   = [0.65 0.65];% [roll pitch] hệ số bù khi đã ổn định
tcn_boost_lp_hz   = 3.0;        % [Hz] bộ lọc bậc 2 lúc cất cánh
tcn_ramp_up_s     = 1.0;        % [s]
tcn_ramp_down_s   = 0.2;        % [s]
tcn_tau_comp_max  = 1.25;       % [N.m]
tcn_stale_s       = 0.05;       % [s]
tcn_sign_xy       = [-1 1];
tcn_comp_cfg = [tcn_comp_enable, tcn_gain_max, tcn_ramp_up_s, tcn_ramp_down_s, tcn_tau_comp_max, tcn_stale_s, ...
                tau_xy_max, tau_z_max, tau_yaw_max_n, tcn_sign_xy];

%% SMC vị trí: [k, lambda, Phi, v_max, a_max, eta]
% Tốc độ do app đặt (mục Động học) và khối GCS Controller giới hạn, nên v_max ở đây để rất lớn. Quỹ đạo dùng tối đa A_FRACTION = 0.6 của a_max,
% phần còn lại dành cho phản hồi: a_max = gia tốc quỹ đạo / 0.6, không nhỏ hơn 3 m/s^2 (giá trị đã bay).
a_fraction   = 0.60;            % phải bằng A_FRACTION của khối GCS Controller
a_max_flown  = 3.0;             % [m/s^2]
v_max_xy = 100;     % [m/s]
v_max_z  = 100;     % [m/s]
a_max_xy = max(a_max_flown, kin_a_xy / a_fraction);     % [m/s^2]
a_max_z  = max(a_max_flown, kin_a_z  / a_fraction);     % [m/s^2]
k_x   = 1.5;        lamda_x = 2.5;    phi_x = 6;      eta_x = 0.01;
k_y   = 1.5;        lamda_y = 2.5;    phi_y = 6;      eta_y = 0.01;
k_z   = 2.0;        lamda_z = 4;      phi_z = 2;      eta_z = 0.0;
pos_param = [k_x, lamda_x, phi_x, v_max_xy, a_max_xy, eta_x;
             k_y, lamda_y, phi_y, v_max_xy, a_max_xy, eta_y;
             k_z, lamda_z, phi_z, v_max_z,  a_max_z,  eta_z];

%% Bộ ước lượng khối lượng tải RLS
lam        = 10.0;
lamF       = 0.998;
P0         = 4.0;
mp_max     = 1.01;      % [kg]
tau_m      = 0.25;
tilt_max   = 0.25;      % [rad] ngưỡng "tư thế ổn định" của RLS, KHÔNG phải giới hạn góc nghiêng
reg_min    = 1.0;
Ts         = 1/50;
err_clip   = 1.5;
vz_max_rls = 1.0;
az_max_rls = 2.0;
rls_cfg = [lam, lamF, P0, mp_max, tau_m, tilt_max, reg_min, Ts, err_clip, vz_max_rls, az_max_rls];

%% Ghi tải vào mô hình Gazebo (có hiệu lực khi PX4 + Gazebo được mở SAU bước này)
sdf_path = '\\wsl.localhost\Ubuntu-22.04\home\drone\PX4-Autopilot\Tools\simulation\gz\models\x500_payload\model.sdf';
if ~isappdata(0, 'x500_collector_active')
    if isempty(which('update_x500_payload_sdf')), addpath(fileparts(mfilename('fullpath'))); end
    sdf_ok = false;  gcs_old = '';  gcs_changed = posixtime(datetime('now', 'TimeZone', 'UTC'));    % lúc model.sdf đổi nội dung lần gần nhất
    if isfile(gcs_use_file)
        try, gcs_x = jsondecode(fileread(gcs_use_file)); gcs_prev = gcs_x.changed; catch, gcs_prev = 0; end
    else
        gcs_prev = 0;
    end
    try
        gcs_old = fileread(sdf_path);
        [sdf_ok, sdf_m_eff] = update_x500_payload_sdf(l, sdf_mp, sdf_path, sdf_lx, sdf_ly, sdf_lz_off, sdf_damping, sdf_friction);
    catch sdf_err
        warning('InitParamGcs:sdfWrite', 'model.sdf CHƯA được cập nhật: %s', sdf_err.message);
    end
    if sdf_ok
        if gcs_prev > 0 && strcmp(gcs_old, fileread(sdf_path)), gcs_changed = gcs_prev; end     % không đổi gì: PX4 + Gazebo đang mở vẫn đúng
        fprintf('[InitParamGcs] model.sdf: L = %.2f m | mp = %.3f kg | lx = %+.3f m | ly = %+.3f m. Nếu vừa đổi số, hãy mở lại PX4 + Gazebo.\n', l, sdf_m_eff, sdf_lx, sdf_ly);
        if ~isfolder(fileparts(gcs_use_file)), mkdir(fileparts(gcs_use_file)); end
        gcs_fid = fopen(gcs_use_file, 'w');
        if gcs_fid > 0
            fprintf(gcs_fid, '%s', jsonencode(struct('L', l, 'mp', sdf_mp, 'lx', sdf_lx, 'ly', sdf_ly, 'a_xy', kin_a_xy, 'a_z', kin_a_z, ...
                'a_max_xy', a_max_xy, 'a_max_z', a_max_z, 'changed', gcs_changed, 'time', char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss')))));
            fclose(gcs_fid);
        end
        clear gcs_fid gcs_old gcs_prev gcs_changed gcs_x
    end
    if l > 2.0 || sdf_mp > 0.8 || abs(sdf_lx) > 0.10 || abs(sdf_ly) > 0.10
        warning('InitParamGcs:outOfTrainingRange', 'Tải nằm ngoài khoảng dữ liệu huấn luyện của V5 (L 0.5-2.0 m, mp 0.01-0.8 kg, |lx|, |ly| <= 0.10 m): TCN có thể kém chính xác.');
    end
end
