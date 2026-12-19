%% ========================================================================
%  Automated Verification Suite for 1D Convection-Diffusion Schemes
% =========================================================================
%  Verifies physical consistency, symmetry, boundedness, textbook
%  benchmarks (Versteeg & Malalasekera Ch. 5), and grid convergence order.
% =========================================================================

clc;
clear;

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'schemes'));

tol = 1e-12;
schemes = {@UDS, @CDS, @Hybrid, @PowerLaw, @QUICK};
names   = {'UDS', 'CDS', 'Hybrid', 'Power-Law', 'QUICK'};

fprintf('Running 1D CFD Solver Verification Suite...\n\n');

%% Test 1: Pure diffusion (u = 0) exact linear profile
L = 1.0; n = 20; dx = L / n; D = 0.1 / dx;
xc = (dx/2 : dx : L - dx/2)';
phi_lin = analyticalSolution(xc, L, 0.0, 1.0, 0.0);

for s = 1:numel(schemes)
    phi = schemes{s}(n, D, 0.0, 1.0, 0.0);
    err = max(abs(phi - phi_lin));
    assert(err < tol, 'Pure diffusion failed for %s (err = %.3e)', names{s}, err);
end
fprintf('[PASS] Test 1: Pure diffusion (u = 0) exact for all 5 schemes.\n');

%% Test 2: Constant field preservation (conservation check)
for s = 1:numel(schemes)
    phi = schemes{s}(15, 0.1/(1/15), 2.5, 3.7, 3.7);
    err = max(abs(phi - 3.7));
    assert(err < tol, 'Constant preservation failed for %s (err = %.3e)', names{s}, err);
end
fprintf('[PASS] Test 2: Constant field preservation verified for all 5 schemes.\n');

%% Test 3: Reversed flow symmetry (F < 0 vs F > 0)
for s = 1:numel(schemes)
    phi_fwd = schemes{s}(20, D,  2.5, 1.0, 0.0);
    phi_rev = schemes{s}(20, D, -2.5, 0.0, 1.0);
    err = max(abs(phi_fwd - flipud(phi_rev)));
    assert(err < tol, 'Flow reversal symmetry failed for %s (err = %.3e)', names{s}, err);
end
fprintf('[PASS] Test 3: Reversed flow symmetry (u = -2.5) verified for all 5 schemes.\n');

%% Test 4: Boundedness at Pe = 5 (N = 5, u = 2.5, gamma = 0.1)
n5 = 5; D5 = 0.1 / (1.0 / n5); F = 2.5;
bounded_idx = [1, 3, 4]; % UDS, Hybrid, Power-Law
for idx = bounded_idx
    phi = schemes{idx}(n5, D5, F, 1.0, 0.0);
    assert(min(phi) >= -tol && max(phi) <= 1.0 + tol, ...
        'Boundedness violated for %s: [%.4f, %.4f]', names{idx}, min(phi), max(phi));
end
fprintf('[PASS] Test 4: Boundedness in [0, 1] verified at Pe = 5 for UDS, Hybrid, Power-Law.\n');

%% Test 5: Versteeg & Malalasekera Example 5.2 (UDS) & 5.3 (Hybrid)
phi_uds_vm = UDS(5, 0.5, 2.5, 1.0, 0.0);
phi_hyb_vm = Hybrid(5, 0.5, 2.5, 1.0, 0.0);
assert(abs(phi_uds_vm(5) - 5/7) < 1e-4, 'UDS Example 5.2 mismatch at node 5.');
assert(max(abs(phi_hyb_vm - [1; 1; 1; 1; 5/7])) < 1e-12, 'Hybrid Example 5.3 mismatch.');
fprintf('[PASS] Test 5: Versteeg & Malalasekera Examples 5.2 & 5.3 verified.\n');

%% Test 6: Extreme Peclet overflow safety (Pe_L = 1000, Pe = 50)
phi_hi = analyticalSolution(xc, 1.0, 1000.0, 1.0, 0.0);
assert(all(isfinite(phi_hi)), 'Analytical solution overflowed at Pe_L = 1000.');
for idx = bounded_idx
    phi = schemes{idx}(20, 0.1/(1/20), 100.0, 1.0, 0.0);
    assert(all(isfinite(phi)) && min(phi) >= -tol && max(phi) <= 1.0 + tol, ...
        'Extreme Pe failed for %s', names{idx});
end
fprintf('[PASS] Test 6: High-Peclet (Pe_L = 1000) stability & overflow safety verified.\n');

%% Test 7: Convergence order check (N = 80 -> 160)
nA = 80; nB = 160;
xcA = ((1/nA)/2 : 1/nA : 1 - (1/nA)/2)';
xcB = ((1/nB)/2 : 1/nB : 1 - (1/nB)/2)';
exA = analyticalSolution(xcA, 1.0, 25.0, 1.0, 0.0);
exB = analyticalSolution(xcB, 1.0, 25.0, 1.0, 0.0);

eA_cds = sqrt(mean((CDS(nA, 0.1*nA, 2.5, 1, 0) - exA).^2));
eB_cds = sqrt(mean((CDS(nB, 0.1*nB, 2.5, 1, 0) - exB).^2));
p_cds  = log2(eA_cds / eB_cds);
assert(abs(p_cds - 2.0) < 0.05, 'CDS convergence order unexpected: %.3f', p_cds);

eA_hyb = sqrt(mean((Hybrid(nA, 0.1*nA, 2.5, 1, 0) - exA).^2));
eB_hyb = sqrt(mean((Hybrid(nB, 0.1*nB, 2.5, 1, 0) - exB).^2));
p_hyb  = log2(eA_hyb / eB_hyb);
assert(abs(p_hyb - 2.0) < 0.05, 'Hybrid convergence order unexpected: %.3f', p_hyb);

fprintf('[PASS] Test 7: Asymptotic 2nd-order convergence verified (CDS: %.2f, Hybrid: %.2f).\n', p_cds, p_hyb);
fprintf('\nAll 7 verification tests PASSED.\n');
