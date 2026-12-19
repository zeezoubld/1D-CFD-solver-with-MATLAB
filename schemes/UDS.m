function phi = UDS(n, D, F, phi0, phiL)
% UDS First-Order Upwind Differencing Scheme for 1D convection-diffusion.
%
%   phi = UDS(n, D, F, phi0, phiL)
%
%   Discretizes the 1D steady convection-diffusion equation on a uniform
%   cell-centered finite-volume grid using first-order upwind interpolation
%   for convection and central differencing for diffusion.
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
%     - Formally 1st-order accurate (exhibits false/numerical diffusion)
%     - Unconditionally bounded and non-oscillatory for all Peclet numbers
%     - Supports both positive (F >= 0) and reversed (F < 0) flow

if n < 1 || n ~= floor(n)
    error('UDS:InvalidGrid', 'Number of cells n must be a positive integer.');
end
if D <= 0
    error('UDS:InvalidDiffusion', 'Diffusion conductance D must be positive.');
end

% Boundary flux coefficients (upwind convection + wall diffusion 2*D)
bw = 2*D + max(F, 0);
be = 2*D + max(-F, 0);

if n == 1
    phi = (bw*phi0 + be*phiL) / (bw + be);
    return;
end

% Sparse tridiagonal system allocation
a = spalloc(n, n, 3*n);
b = zeros(n, 1);

% Interior UDS coefficients
aW = D + max(F, 0);
aE = D + max(-F, 0);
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
