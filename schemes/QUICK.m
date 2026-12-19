function phi = QUICK(n, D, F, phi0, phiL)
% QUICK Quadratic Upstream Interpolation for Convective Kinematics.
%
%   phi = QUICK(n, D, F, phi0, phiL)
%
%   Discretizes the 1D steady convection-diffusion equation using Leonard's
%   three-point upstream-weighted quadratic interpolation for convective
%   fluxes and consistent quadratic wall-gradient boundary conditions.
%
%   Inputs:
%     n    - Number of control volumes (integer >= 3)
%     D    - Diffusion conductance gamma/dx (D > 0)
%     F    - Convective mass flux rho*u (positive or negative)
%     phi0 - Left Dirichlet boundary value phi(0)
%     phiL - Right Dirichlet boundary value phi(L)
%
%   Output:
%     phi  - Column vector (n x 1) of cell-centered values
%
%   Properties:
%     - 3rd-order convective accuracy on uniform grids
%     - Bounded for cell Peclet numbers |Pe| < 8/3 (~2.67); may exhibit
%       slight overshoots/undershoots near steep gradients for |Pe| >= 8/3
%     - Handles reversed flow (F < 0) via exact domain reflection symmetry

if n < 3 || n ~= floor(n)
    error('QUICK:InvalidGrid', 'QUICK requires an integer n >= 3 cells.');
end
if D <= 0
    error('QUICK:InvalidDiffusion', 'Diffusion conductance D must be positive.');
end

% Handle negative velocity (F < 0) via exact domain symmetry x -> L - x
if F < 0
    phi = flipud(QUICK(n, D, -F, phiL, phi0));
    return;
end

% Sparse 4-diagonal system allocation
a = spalloc(n, n, 4*n);
b = zeros(n, 1);

% Cell 1: quadratic fit through (0, phi0), (dx/2, phi1), (3*dx/2, phi2)
a(1, 1) =  4*D + F;
a(1, 2) = -(4*D/3 - F/3);
b(1)    =  (8*D/3 + 4*F/3) * phi0;

% Cell 2: west face matches Cell 1 east face; east face uses interior QUICK
a(2, 1) = -(D + 9*F/8);
a(2, 2) =  2*D + 5*F/12;
a(2, 3) = -(D - 3*F/8);
b(2)    = -(F/3) * phi0;

% Interior cells (i = 3 .. n-1)
aW  =  D + 7*F/8;
aE  =  D - 3*F/8;
aWW = -F/8;
aP  =  2*D + 3*F/8;

for i = 3:n-1
    a(i, i-2) = -aWW;
    a(i, i-1) = -aW;
    a(i, i)   =  aP;
    a(i, i+1) = -aE;
end

% Last cell (i = n): quadratic wall gradient at x = L
a(n, n-2) =  F/8;
a(n, n-1) = -(4*D/3 + 3*F/4);
a(n, n)   =  4*D - 3*F/8;
b(n)      =  (8*D/3 - F) * phiL;

% Solve linear system
phi = a \ b;

end
