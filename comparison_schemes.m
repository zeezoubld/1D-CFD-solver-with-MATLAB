%% ========================================================================
%  1D Convection-Diffusion Scheme Comparison & Grid Convergence Study
% =========================================================================
%  Benchmarks UDS, CDS, Hybrid, Power-Law, and QUICK against the exact
%  analytical solution for the classic convection-diffusion test case:
%    L = 1 m, rho = 1 kg/m^3, u = 2.5 m/s, gamma = 0.1, Pe_L = 25
%    phi(0) = 1, phi(L) = 0
%
%  Outputs:
%    - Console tables: L2 errors, L-infinity errors, observed orders
%    - Figure 1: Profile comparison at N = 20 (Pe = 1.25)
%    - Figure 2: High-Peclet stability comparison at N = 5 (Pe = 5.0)
%    - Figure 3: Grid convergence in L2 norm with reference slopes
%    - Figure 4: Grid convergence in L-infinity norm with reference slopes
% =========================================================================

clc;
clear;
close all;

% Ensure scheme functions are on the MATLAB path
addpath(fullfile(fileparts(mfilename('fullpath')), 'schemes'));

% Set to true to export figures into results/
save_figures = false;

fprintf('============================================================\n');
fprintf('         1D CONVECTION-DIFFUSION SCHEME COMPARISON\n');
fprintf('============================================================\n\n');

%% Problem definition
L     = 1.0;        % Domain length [m]
rho   = 1.0;        % Density [kg/m^3]
u     = 2.5;        % Velocity [m/s]
gamma = 0.1;        % Diffusion coefficient [kg/(m*s)]
phi0  = 1.0;        % Left boundary value phi(0)
phiL  = 0.0;        % Right boundary value phi(L)

N_values     = [10, 20, 40, 80, 160];
scheme_names = {'UDS', 'CDS', 'Hybrid', 'Power-Law', 'QUICK'};
nSchemes     = numel(scheme_names);

F    = rho * u;
Pe_L = rho * u * L / gamma;

fprintf('--- Problem Information ---\n');
fprintf('Domain length L      : %.3f m\n', L);
fprintf('Density rho          : %.3f kg/m^3\n', rho);
fprintf('Velocity u           : %.3f m/s\n', u);
fprintf('Diffusion gamma      : %.3f\n', gamma);
fprintf('Left boundary phi(0) : %.3f\n', phi0);
fprintf('Right boundary phi(L): %.3f\n', phiL);
fprintf('Domain Peclet Pe_L   : %.3f\n\n', Pe_L);

%% High-resolution analytical reference
xa          = linspace(0, L, 1000)';
phi_exact_a = analyticalSolution(xa, L, Pe_L, phi0, phiL);

%% Grid convergence study
L2_error   = zeros(numel(N_values), nSchemes);
Linf_error = zeros(numel(N_values), nSchemes);

for k = 1:numel(N_values)
    n  = N_values(k);
    dx = L / n;
    xc = (dx/2 : dx : L - dx/2)';
    D  = gamma / dx;

    phi_exact = analyticalSolution(xc, L, Pe_L, phi0, phiL);

    sols = { ...
        UDS(n, D, F, phi0, phiL), ...
        CDS(n, D, F, phi0, phiL), ...
        Hybrid(n, D, F, phi0, phiL), ...
        PowerLaw(n, D, F, phi0, phiL), ...
        QUICK(n, D, F, phi0, phiL) ...
    };

    for s = 1:nSchemes
        diff_phi        = sols{s}(:) - phi_exact;
        L2_error(k, s)   = sqrt(mean(diff_phi.^2));
        Linf_error(k, s) = max(abs(diff_phi));
    end
end

%% Observed convergence orders
L2_order   = log2(L2_error(1:end-1, :) ./ L2_error(2:end, :));
Linf_order = log2(Linf_error(1:end-1, :) ./ Linf_error(2:end, :));

%% Display L2 error table
fprintf('=========================================================================\n');
fprintf('                              L2 ERROR\n');
fprintf('=========================================================================\n');
fprintf('%6s %6s %12s %12s %12s %12s %12s\n', 'N', 'Pe', scheme_names{:});
fprintf('-------------------------------------------------------------------------\n');
for k = 1:numel(N_values)
    Pe_cell = Pe_L / N_values(k);
    fprintf('%6d %6.2f %12.5e %12.5e %12.5e %12.5e %12.5e\n', ...
        N_values(k), Pe_cell, L2_error(k, :));
end

%% Display L-infinity error table
fprintf('\n=========================================================================\n');
fprintf('                          L-INFINITY ERROR\n');
fprintf('=========================================================================\n');
fprintf('%6s %6s %12s %12s %12s %12s %12s\n', 'N', 'Pe', scheme_names{:});
fprintf('-------------------------------------------------------------------------\n');
for k = 1:numel(N_values)
    Pe_cell = Pe_L / N_values(k);
    fprintf('%6d %6.2f %12.5e %12.5e %12.5e %12.5e %12.5e\n', ...
        N_values(k), Pe_cell, Linf_error(k, :));
end

%% Display observed L2 convergence rates
fprintf('\n=========================================================================\n');
fprintf('                    OBSERVED L2 CONVERGENCE ORDER\n');
fprintf('=========================================================================\n');
fprintf('%11s %12s %12s %12s %12s %12s\n', 'Grid', scheme_names{:});
fprintf('-------------------------------------------------------------------------\n');
for k = 1:numel(N_values)-1
    grid_lbl = sprintf('%d -> %d', N_values(k), N_values(k+1));
    fprintf('%11s %12.3f %12.3f %12.3f %12.3f %12.3f\n', ...
        grid_lbl, L2_order(k, :));
end

%% Display observed L-infinity convergence rates
fprintf('\n=========================================================================\n');
fprintf('                 OBSERVED L-INFINITY CONVERGENCE ORDER\n');
fprintf('=========================================================================\n');
fprintf('%11s %12s %12s %12s %12s %12s\n', 'Grid', scheme_names{:});
fprintf('-------------------------------------------------------------------------\n');
for k = 1:numel(N_values)-1
    grid_lbl = sprintf('%d -> %d', N_values(k), N_values(k+1));
    fprintf('%11s %12.3f %12.3f %12.3f %12.3f %12.3f\n', ...
        grid_lbl, Linf_order(k, :));
end

%% Detailed profile comparison at N = 20 (Pe = 1.25)
n20  = 20;
dx20 = L / n20;
xc20 = (dx20/2 : dx20 : L - dx20/2)';
D20  = gamma / dx20;

phi20 = { ...
    UDS(n20, D20, F, phi0, phiL), ...
    CDS(n20, D20, F, phi0, phiL), ...
    Hybrid(n20, D20, F, phi0, phiL), ...
    PowerLaw(n20, D20, F, phi0, phiL), ...
    QUICK(n20, D20, F, phi0, phiL) ...
};

fprintf('\n=====================================================\n');
fprintf('           COMPARISON SUMMARY AT N = 20\n');
fprintf('=====================================================\n');
fprintf('%-12s %16s %16s\n', 'Scheme', 'L2 Error', 'L-infinity');
fprintf('-----------------------------------------------------\n');
for s = 1:nSchemes
    fprintf('%-12s %16.6e %16.6e\n', scheme_names{s}, L2_error(2, s), Linf_error(2, s));
end

markers = {'o-', 's-', '^-', 'd-', 'x-'};

%% Plot 1: Profile comparison at N = 20
f1 = figure('Color', 'w');
plot(xa, phi_exact_a, 'k--', 'LineWidth', 2.0, 'DisplayName', 'Analytical');
hold on;
for s = 1:nSchemes
    plot(xc20, phi20{s}, markers{s}, 'LineWidth', 1.4, 'DisplayName', scheme_names{s});
end
xlabel('x [m]');
ylabel('\phi');
title(sprintf('Comparison of Discretization Schemes (N = %d, Pe = %.2f)', n20, Pe_L/n20));
legend('Location', 'southwest');
grid on;

%% Plot 2: High-Peclet stability demonstration at N = 5 (Pe = 5.0)
n5  = 5;
dx5 = L / n5;
xc5 = (dx5/2 : dx5 : L - dx5/2)';
D5  = gamma / dx5;

phi5 = { ...
    UDS(n5, D5, F, phi0, phiL), ...
    CDS(n5, D5, F, phi0, phiL), ...
    Hybrid(n5, D5, F, phi0, phiL), ...
    PowerLaw(n5, D5, F, phi0, phiL), ...
    QUICK(n5, D5, F, phi0, phiL) ...
};

f2 = figure('Color', 'w');
plot(xa, phi_exact_a, 'k--', 'LineWidth', 2.0, 'DisplayName', 'Analytical');
hold on;
for s = 1:nSchemes
    plot(xc5, phi5{s}, markers{s}, 'LineWidth', 1.4, 'DisplayName', scheme_names{s});
end
xlabel('x [m]');
ylabel('\phi');
title(sprintf('High-Peclet Stability Test (N = %d, Pe = %.1f > 2)', n5, Pe_L/n5));
legend('Location', 'northwest');
grid on;

%% Plot 3: L2 grid convergence with reference slopes
f3 = figure('Color', 'w');
for s = 1:nSchemes
    loglog(N_values, L2_error(:, s), markers{s}, 'LineWidth', 1.5, 'DisplayName', scheme_names{s});
    hold on;
end
% Reference slopes
ref1 = 0.8 * (N_values / N_values(1)).^(-1);
ref2 = 0.15 * (N_values / N_values(1)).^(-2);
loglog(N_values, ref1, 'k:', 'LineWidth', 1.2, 'DisplayName', 'O(\Delta x)');
loglog(N_values, ref2, 'k-.', 'LineWidth', 1.2, 'DisplayName', 'O(\Delta x^2)');
xlabel('Number of cells N');
ylabel('L_2 Error');
title('Grid Convergence Study (L_2 Norm)');
legend('Location', 'southwest');
grid on;

%% Plot 4: L-infinity grid convergence with reference slopes
f4 = figure('Color', 'w');
for s = 1:nSchemes
    loglog(N_values, Linf_error(:, s), markers{s}, 'LineWidth', 1.5, 'DisplayName', scheme_names{s});
    hold on;
end
ref1_inf = 0.4 * (N_values / N_values(1)).^(-1);
ref2_inf = 0.4 * (N_values / N_values(1)).^(-2);
loglog(N_values, ref1_inf, 'k:', 'LineWidth', 1.2, 'DisplayName', 'O(\Delta x)');
loglog(N_values, ref2_inf, 'k-.', 'LineWidth', 1.2, 'DisplayName', 'O(\Delta x^2)');
xlabel('Number of cells N');
ylabel('L_\infty Error');
title('Grid Convergence Study (L_\infty Norm)');
legend('Location', 'southwest');
grid on;

%% Optional figure export
if save_figures
    out_dir = fullfile(fileparts(mfilename('fullpath')), 'results');
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end
    exportgraphics(f1, fullfile(out_dir, 'comparison_N20.png'), 'Resolution', 300);
    exportgraphics(f2, fullfile(out_dir, 'stability_N5.png'), 'Resolution', 300);
    exportgraphics(f3, fullfile(out_dir, 'convergence_L2.png'), 'Resolution', 300);
    exportgraphics(f4, fullfile(out_dir, 'convergence_Linf.png'), 'Resolution', 300);
    fprintf('\nFigures saved to: %s\n', out_dir);
end

fprintf('\n============================================================\n');
fprintf('                COMPARISON STUDY COMPLETED\n');
fprintf('============================================================\n');
