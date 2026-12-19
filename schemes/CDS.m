function phi = CDS(n, D, F, phi0, phiL)
% CDS Central Differencing Scheme for 1D convection-diffusion.
%
%   phi = CDS(n, D, F, phi0, phiL)
%
%   Discretizes the 1D steady convection-diffusion equation on a uniform
%   cell-centered finite-volume grid using linear (central) interpolation
%   for both convection and diffusion fluxes.
%
%   Inputs:
%     n    - Number of control volumes (integer >= 1)
%     D    - Diffusion conductance gamma/dx (D > 0)
%     F    - Convective mass flux rho*u (positive or negative)
%     phi0 - Left Dirichlet boundary value phi(0)
%     phiL - Right Dirichlet boundary value phi(L)
%
%   Output:
%     phi  - Column vector (n x 1) of cell-centered values
%
%   Properties:
%     - Formally 2nd-order accurate
%     - Bounded and non-oscillatory only when |Pe| = |F/D| < 2
%     - Produces unphysical spatial oscillations for |Pe| >= 2

if n < 1 || n ~= floor(n)
    error('CDS:InvalidGrid', 'Number of cells n must be a positive integer.');
end
if D <= 0
    error('CDS:InvalidDiffusion', 'Diffusion conductance D must be positive.');
end

% Boundary flux coefficients
bw = 2*D + F;
be = 2*D - F;

if n == 1
    phi = (bw*phi0 + be*phiL) / (4*D);
    return;
end

% Sparse tridiagonal system allocation
a = spalloc(n, n, 3*n);
b = zeros(n, 1);

% Interior CDS coefficients
aW = D + F/2;
aE = D - F/2;
aP = aW + aE;

% Left boundary cell (i = 1)
a(1, 1) = aE + bw;
a(1, 2) = -aE;
b(1)    = bw * phi0;

% Interior cells (i = 2 .. n-1)
for i = 2:n-1
    a(i, i-1) = -aW;
    a(i, i)   =  aP;
    a(i, i+1) = -aE;
end

% Right boundary cell (i = n)
a(n, n-1) = -aW;
a(n, n)   =  aW + be;
b(n)      =  be * phiL;

% Solve linear system
phi = a \ b;

end
