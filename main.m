%% ========================================================================
%  1D Steady Convection-Diffusion Finite Volume Solver (Interactive)
% =========================================================================
%  Solves: d/dx(rho * u * phi) = d/dx(gamma * dphi/dx) on [0, L]
%  Subject to Dirichlet boundary conditions: phi(0) = phi0, phi(L) = phiL
%
%  Available discretization schemes:
%    1 - UDS       (First-Order Upwind Differencing)
%    2 - CDS       (Central Differencing)
%    3 - Hybrid    (Spalding's Hybrid Differencing)
%    4 - Power-Law (Patankar's Power-Law Scheme)
%    5 - QUICK     (Quadratic Upstream Interpolation)
%    6 - Compare All Schemes
% =========================================================================

clc;
clear;
close all;

% Ensure scheme functions are on the MATLAB path
addpath(fullfile(fileparts(mfilename('fullpath')), 'schemes'));

fprintf('================================================\n');
fprintf('     1D Convection-Diffusion FVM Solver\n');
fprintf('================================================\n\n');

%% Problem parameters
L     = input('Enter the domain length L [m]          : ');
n     = input('Enter the number of cells N            : ');
rho   = input('Enter the density rho [kg/m^3]         : ');
u     = input('Enter the velocity u [m/s]             : ');
gamma = input('Enter the diffusion coefficient gamma  : ');

% Basic input validation
if L <= 0
    error('Domain length L must be positive.');
end
if n < 1 || n ~= floor(n)
    error('Number of cells N must be a positive integer.');
end
if gamma <= 0
    error('Diffusion coefficient gamma must be positive.');
end

%% Boundary conditions
phi0 = input('Enter the left boundary value phi(0)   : ');
phiL = input('Enter the right boundary value phi(L)  : ');

%% Mesh and dimensionless parameters
dx   = L / n;
xc   = (dx/2 : dx : L - dx/2)';

F    = rho * u;
D    = gamma / dx;
Pe   = F / D;
Pe_L = rho * u * L / gamma;

fprintf('\n--- Problem Information ---\n');
fprintf('Number of cells      : %d\n', n);
fprintf('Cell size dx         : %.5f m\n', dx);
fprintf('Convective flux F    : %.4f\n', F);
fprintf('Diffusive cond. D    : %.4f\n', D);
fprintf('Cell Peclet Pe       : %.4f\n', Pe);
fprintf('Domain Peclet Pe_L   : %.4f\n', Pe_L);

%% Scheme selection
fprintf('\nChoose the discretization scheme:\n');
fprintf('  1 - UDS       (Upwind Differencing)\n');
fprintf('  2 - CDS       (Central Differencing)\n');
fprintf('  3 - Hybrid    (Spalding Hybrid)\n');
fprintf('  4 - Power-Law (Patankar Power-Law)\n');
fprintf('  5 - QUICK     (Quadratic Upwind)\n');
fprintf('  6 - Compare All Schemes\n');

choice = input('\nEnter your choice (1-6): ');

%% Analytical solution
xa        = linspace(0, L, 500)';
phi_exact = analyticalSolution(xc, L, Pe_L, phi0, phiL);
phi_ana   = analyticalSolution(xa, L, Pe_L, phi0, phiL);

if choice >= 1 && choice <= 5
    switch choice
        case 1
            scheme = 'UDS';
            fprintf('\nRunning Upwind Differencing Scheme (UDS)...\n');
            phi = UDS(n, D, F, phi0, phiL);
        case 2
            scheme = 'CDS';
            fprintf('\nRunning Central Differencing Scheme (CDS)...\n');
            if abs(Pe) >= 2
                fprintf('Warning: |Pe| = %.3f >= 2; CDS may exhibit oscillations.\n', abs(Pe));
            end
            phi = CDS(n, D, F, phi0, phiL);
        case 3
            scheme = 'Hybrid';
            fprintf('\nRunning Hybrid Differencing Scheme...\n');
            phi = Hybrid(n, D, F, phi0, phiL);
        case 4
            scheme = 'Power-Law';
            fprintf('\nRunning Power-Law Differencing Scheme...\n');
            phi = PowerLaw(n, D, F, phi0, phiL);
        case 5
            scheme = 'QUICK';
            fprintf('\nRunning QUICK Scheme...\n');
            if abs(Pe) >= 8/3
                fprintf('Warning: |Pe| = %.3f >= 8/3; QUICK may overshoot near steep gradients.\n', abs(Pe));
            end
            phi = QUICK(n, D, F, phi0, phiL);
    end

    % Compute accuracy metrics
    L2_err   = sqrt(mean((phi - phi_exact).^2));
    Linf_err = max(abs(phi - phi_exact));

    fprintf('\n--- Accuracy Summary (%s) ---\n', scheme);
    fprintf('L2 Error        : %.6e\n', L2_err);
    fprintf('L-infinity Error: %.6e\n', Linf_err);

    % Plot numerical vs analytical profile
    figure('Color', 'w');
    plot(xa, phi_ana, 'k--', 'LineWidth', 1.8, 'DisplayName', 'Analytical');
    hold on;
    plot(xc, phi, 'bo-', 'LineWidth', 1.5, 'MarkerSize', 6, 'DisplayName', scheme);
    xlabel('x [m]');
    ylabel('\phi');
    title(sprintf('%s vs Analytical Solution (N = %d, Pe = %.2f)', scheme, n, Pe));
    legend('Location', 'best');
    grid on;

elseif choice == 6
    fprintf('\nRunning all discretization schemes...\n');
    phi_UDS      = UDS(n, D, F, phi0, phiL);
    phi_CDS      = CDS(n, D, F, phi0, phiL);
    phi_Hybrid   = Hybrid(n, D, F, phi0, phiL);
    phi_PowerLaw = PowerLaw(n, D, F, phi0, phiL);

    if n >= 3
        phi_QUICK = QUICK(n, D, F, phi0, phiL);
        all_names = {'UDS', 'CDS', 'Hybrid', 'Power-Law', 'QUICK'};
        all_phi   = {phi_UDS, phi_CDS, phi_Hybrid, phi_PowerLaw, phi_QUICK};
    else
        fprintf('Note: QUICK skipped because it requires N >= 3 cells.\n');
        all_names = {'UDS', 'CDS', 'Hybrid', 'Power-Law'};
        all_phi   = {phi_UDS, phi_CDS, phi_Hybrid, phi_PowerLaw};
    end

    fprintf('\n%-12s %15s %15s\n', 'Scheme', 'L2 Error', 'L-infinity');
    fprintf('---------------------------------------------\n');
    for s = 1:numel(all_names)
        err_L2   = sqrt(mean((all_phi{s} - phi_exact).^2));
        err_Linf = max(abs(all_phi{s} - phi_exact));
        fprintf('%-12s %15.6e %15.6e\n', all_names{s}, err_L2, err_Linf);
    end

    markers = {'o-', 's-', '^-', 'd-', 'x-'};
    figure('Color', 'w');
    plot(xa, phi_ana, 'k--', 'LineWidth', 2.0, 'DisplayName', 'Analytical');
    hold on;
    for s = 1:numel(all_names)
        plot(xc, all_phi{s}, markers{s}, 'LineWidth', 1.4, 'DisplayName', all_names{s});
    end
    xlabel('x [m]');
    ylabel('\phi');
    title(sprintf('Scheme Comparison (N = %d, Pe = %.2f, Pe_L = %.1f)', n, Pe, Pe_L));
    legend('Location', 'best');
    grid on;

else
    error('Invalid choice. Please enter an integer between 1 and 6.');
end
