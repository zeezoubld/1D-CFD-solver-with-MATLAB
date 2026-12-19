function phi = PowerLaw(n, D, F, phi0, phiL)
% POWERLAW Patankar's Power-Law Scheme for 1D convection-diffusion.
%
%   phi = PowerLaw(n, D, F, phi0, phiL)
%
%   Approximates the exact 1D exponential convection-diffusion profile using
%   Patankar's polynomial weighting function A(|Pe|) = max((1 - 0.1*|Pe|)^5, 0)
%   for both interior faces (conductance D) and boundary faces (conductance 2*D).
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
%     - Unconditionally bounded and non-oscillatory for all Peclet numbers
%     - Closely matches the exact 1D exponential solution across all regimes
%     - Smooth transition from central-like diffusion (|Pe| -> 0) to pure
%       upwind convection (|Pe| >= 10)

if n < 1 || n ~= floor(n)
    error('PowerLaw:InvalidGrid', 'Number of cells n must be a positive integer.');
end
if D <= 0
    error('PowerLaw:InvalidDiffusion', 'Diffusion conductance D must be positive.');
end

% Boundary face Peclet number (half-cell distance => conductance = 2*D)
Pe_b = F / (2*D);
A_b  = max((1 - 0.1*abs(Pe_b))^5, 0);
bw   = 2*D*A_b + max(F, 0);
be   = 2*D*A_b + max(-F, 0);

if n == 1
    phi = (bw*phi0 + be*phiL) / (bw + be);
    return;
end

% Sparse tridiagonal system allocation
a = spalloc(n, n, 3*n);
b = zeros(n, 1);

% Interior cell Peclet number and Power-Law weighting function
Pe = F / D;
A  = max((1 - 0.1*abs(Pe))^5, 0);

% Interior Power-Law coefficients
aW = D*A + max(F, 0);
aE = D*A + max(-F, 0);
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
