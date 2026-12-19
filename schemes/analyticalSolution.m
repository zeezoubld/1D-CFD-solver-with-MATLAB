function phi = analyticalSolution(x, L, Pe_L, phi0, phiL)
% ANALYTICALSOLUTION Exact solution of the 1D steady convection-diffusion equation.
%
%   phi = analyticalSolution(x, L, Pe_L, phi0, phiL)
%
%   Solves: d/dx(rho*u*phi) = d/dx(gamma * dphi/dx) on [0, L]
%   with Dirichlet boundary conditions phi(0) = phi0 and phi(L) = phiL.
%
%   Inputs:
%     x    - Spatial coordinate(s) in [0, L] (scalar or array)
%     L    - Domain length [m] (L > 0)
%     Pe_L - Global (domain) Peclet number: rho * u * L / gamma
%     phi0 - Left boundary value phi(0)
%     phiL - Right boundary value phi(L)
%
%   Output:
%     phi  - Exact analytical scalar field at x (same size as x)
%
%   Notes:
%     Handles pure diffusion (Pe_L == 0) without 0/0 NaN and uses an
%     overflow-safe exponential reformulation for large positive Pe_L.

if L <= 0
    error('analyticalSolution:InvalidLength', 'Domain length L must be positive.');
end

xi = x ./ L;

if abs(Pe_L) < 1e-12
    % Pure diffusion limit: linear profile
    phi = phi0 + (phiL - phi0) .* xi;
elseif Pe_L > 0
    % Overflow-safe form for large positive Peclet numbers
    exp_neg_Pe = exp(-Pe_L);
    phi = phi0 + (phiL - phi0) .* (exp(Pe_L .* (xi - 1)) - exp_neg_Pe) ./ (1 - exp_neg_Pe);
else
    % Negative Peclet number (all exponentials are in (0, 1])
    phi = phi0 + (phiL - phi0) .* (exp(Pe_L .* xi) - 1) ./ (exp(Pe_L) - 1);
end

end
