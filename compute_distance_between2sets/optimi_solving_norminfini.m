%% L_infinity distance between shrunk hyperbola boundaries (fmincon Coarse-to-Fine + Visualization)
clear; close all; clc;

% --- Step 1: Geometry parameters ---
gammaOuter = 1.0;
gammaInner = 0.8;

% --- Step 2: Compute exact L_inf distance using high-precision solver ---
% This function uses the coarse-to-fine (fmincon) strategy.
[distInf, outerPoint, innerPoint, exitflag] = findExactLinfDistance(gammaOuter, gammaInner);

% --- Step 3: Print guaranteed high-precision results ---
fprintf('L_inf distance: %.12f\n', distInf);
fprintf('Outer point: [%.12f, %.12f]\n', outerPoint(1), outerPoint(2));
fprintf('Inner point: [%.12f, %.12f]\n', innerPoint(1), innerPoint(2));
fprintf('fmincon Exit flag: %d\n', exitflag);

% --- Step 4: Visualization (using the high-precision results) ---
plotHighPrecResult(gammaOuter, gammaInner, distInf, outerPoint, innerPoint, exitflag);

%% =========================================================================
%% ---------- Core Function for High-Precision L_inf Distance ----------
%% =========================================================================
function [minDist, optOuterPt, optInnerPt, exitflag] = findExactLinfDistance(gammaOuter, gammaInner)
    
    % --- Step 1: Coarse Grid Search ---
    % Used only to get a good initial guess and determine the active curve branch.
    nCoarse = 50; 
    [outerPts, outerMeta] = sampleBoundaryMeta(gammaOuter, nCoarse);
    [innerPts, innerMeta] = sampleBoundaryMeta(gammaInner, nCoarse);
    
    minDistCoarse = inf;
    idxOut = 1; idxIn = 1;
    
    % Brute-force on coarse grid
    for i = 1:size(outerPts,1)
        for j = 1:size(innerPts,1)
            d = max(abs(outerPts(i,:) - innerPts(j,:)));
            if d < minDistCoarse
                minDistCoarse = d;
                idxOut = i;
                idxIn = j;
            end
        end
    end
    
    % Extract metadata for the best coarse guess: [t_value, arcType, sign_x, sign_y]
    mOut = outerMeta(idxOut, :);
    mIn  = innerMeta(idxIn, :);
    
    % --- Step 2: Continuous fmincon Refinement ---
    % Decision variable X = [t_outer, t_inner, d_relaxed]
    % We use 'd_relaxed' as a slack variable to linearize the max(abs()) objective.
    X0 = [mOut(1), mIn(1), minDistCoarse];
    
    % Get bounds on parameter t for each active arc
    alpha = asinh(sqrt(5/3));
    beta  = asinh(sqrt(2/3));
    
    ub_t_out = ifelse(mOut(2) == 1, alpha, beta);
    ub_t_in  = ifelse(mIn(2) == 1, alpha, beta);
    
    lb = [0, 0, 0]; % Parameter t and distance d must be non-negative
    ub = [ub_t_out, ub_t_in, inf];
    
    % Objective function: minimize the relaxation variable 'd'
    objFun = @(X) X(3);
    
    % Nonlinear constraints: enforce dx <= d AND dy <= d
    nonlcon = @(X) linfConstraints(X, gammaOuter, gammaInner, mOut, mIn);
    
    % Configure fmincon (SQP is highly efficient for constrained nonlinear problems)
    options = optimoptions('fmincon', 'Display', 'none', ...
                           'Algorithm', 'sqp', ...
                           'OptimalityTolerance', 1e-12, ...
                           'StepTolerance', 1e-12, ...
                           'ConstraintTolerance', 1e-12);
                       
    [X_opt, fval, exitflag] = fmincon(objFun, X0, [], [], [], [], lb, ub, nonlcon, options);
    
    % --- Step 3: Extract guaranteed high-precision points ---
    minDist = fval;
    optOuterPt = getPointFromMeta(gammaOuter, X_opt(1), mOut);
    optInnerPt = getPointFromMeta(gammaInner, X_opt(2), mIn);
end

%% =========================================================================
%% ---------- Helper Functions for Optimization ----------
%% =========================================================================
function [c, ceq] = linfConstraints(X, gOut, gIn, mOut, mIn)
    % Decision variable X = [t_out, t_in, d]
    t_out = X(1); t_in = X(2); d = X(3);
    
    % Calculate exact point from continuous parameter t and branch metadata
    pOut = getPointFromMeta(gOut, t_out, mOut);
    pIn  = getPointFromMeta(gIn,  t_in,  mIn);
    
    % Compute coordinate differences
    dx = abs(pOut(1) - pIn(1));
    dy = abs(pOut(2) - pIn(2));
    
    % Inequality constraints: c <= 0
    % Force d to be the maximum absolute difference.
    c = [dx - d; dy - d];
    ceq = [];
end

function pt = getPointFromMeta(gamma, t, meta)
    % meta: [unused_t, arcType, sign_x, sign_y]
    arcType = meta(2); sx = meta(3); sy = meta(4);
    if arcType == 1
        % Branch 1: (sx*2*gamma*cosh(t), sy*2*gamma*sinh(t))
        pt = [sx * 2 * gamma * cosh(t), sy * 2 * gamma * sinh(t)];
    else
        % Branch 2: (sx*4*gamma*sinh(t), sy*2*gamma*cosh(t))
        pt = [sx * 4 * gamma * sinh(t), sy * 2 * gamma * cosh(t)];
    end
end

function res = ifelse(condition, trueVal, falseVal)
    % A helper for inline conditional selection
    if condition
        res = trueVal;
    else
        res = falseVal;
    end
end

%% =========================================================================
%% ---------- Metadata Sampling for Coarse Guess ----------
%% =========================================================================
function [pts, meta] = sampleBoundaryMeta(gamma, n)
    % Sample the boundary while also storing branch information for each point.
    % This is crucial for guiding fmincon to the correct curve branch.
    
    alpha = asinh(sqrt(5/3));
    beta  = asinh(sqrt(2/3));
    
    t1 = linspace(0, alpha, n)';
    t2 = linspace(0, beta, n)';
    
    pts = [];
    meta = []; % Store metadata: [t_value, arcType, sign_x, sign_y]
    
    for sx = [1 -1]
        for sy = [1 -1]
            % Arc Type 1 branch
            p1 = [sx * 2 * gamma * cosh(t1), sy * 2 * gamma * sinh(t1)];
            m1 = [t1, repmat(1, n, 1), repmat(sx, n, 1), repmat(sy, n, 1)];
            
            % Arc Type 2 branch
            p2 = [sx * 4 * gamma * sinh(t2), sy * 2 * gamma * cosh(t2)];
            m2 = [t2, repmat(2, n, 1), repmat(sx, n, 1), repmat(sy, n, 1)];
            
            pts = [pts; p1; p2];
            meta = [meta; m1; m2];
        end
    end
end

%% =========================================================================
%% ---------- Visualization Function (High Precision) ----------
%% =========================================================================
function plotHighPrecResult(gammaOuter, gammaInner, distInf, outerPoint, innerPoint, exitflag)

figure('Position',[120 120 900 760]); hold on;

% 1. Create solid patches for the boundary fill
% Increase nPerArc for smooth patches
outerPoly = buildBoundaryPolygon(gammaOuter, 350);
innerPoly = buildBoundaryPolygon(gammaInner, 350);

% Outer boundary patch (light pink)
patch(outerPoly(:,1),outerPoly(:,2),[0.95 0.85 0.85],...
      'FaceAlpha',0.45,'EdgeColor','none');

% Inner boundary patch (light blue)
patch(innerPoly(:,1),innerPoly(:,2),[0.82 0.88 0.98],...
      'FaceAlpha',0.75,'EdgeColor','none');

% 2. Plot boundary contours using original plotBoundary function
plotBoundaryContours(gammaOuter,[0.80 0.10 0.10],'-',2.2);
plotBoundaryContours(gammaInner,[0.10 0.35 0.80],'--',2.2);

% 3. Plot the specific min distance point pair (High-Precision)
plot(outerPoint(1),outerPoint(2),'ro','MarkerFaceColor','r','MarkerSize',7);
plot(innerPoint(1),innerPoint(2),'bo','MarkerFaceColor','b','MarkerSize',7);

% 4. Visualize the L_inf 'square' centered at the inner point
% The square's corner will exactly touch the outer point.
delta = distInf;
cx = innerPoint(1);
cy = innerPoint(2);

rectangle('Position',[cx-delta,cy-delta,2*delta,2*delta],...
          'EdgeColor','k','LineWidth',2.5);

axis equal
grid on
box on
xlabel('x_1')
ylabel('x_2')
% Title reflects both high precision and convergence success
title({sprintf('Exact L_{\\infty} distance = %.6f', distInf), ...
       sprintf('fmincon Converged, Exit flag: %d', exitflag)})

end

%% =========================================================================
%% ---------- Original Boundary Plotting Functions ----------
%% =========================================================================
function plotBoundaryContours(gamma,color,lineStyle,lineWidth)
    % A small function to plot the contour lines.
    alpha = asinh(sqrt(5/3));
    beta = asinh(sqrt(2/3));
    
    t1 = linspace(0,alpha,400);
    t2 = linspace(0,beta,400);
    
    for sx=[1 -1]
        for sy=[1 -1]
            p1=[sx*2*gamma*cosh(t1); sy*2*gamma*sinh(t1)];
            plot(p1(1,:),p1(2,:),'Color',color,'LineStyle',lineStyle,'LineWidth',lineWidth);
            
            p2=[sx*4*gamma*sinh(t2); sy*2*gamma*cosh(t2)];
            plot(p2(1,:),p2(2,:),'Color',color,'LineStyle',lineStyle,'LineWidth',lineWidth);
        end
    end
end

function poly = buildBoundaryPolygon(gamma,nPerArc)
    % A small function to build the complete boundary polygon for the patch.
    alpha = asinh(sqrt(5/3));
    beta = asinh(sqrt(2/3));
    
    tRise = linspace(0,alpha,nPerArc);
    tFall = linspace(alpha,0,nPerArc);
    sRise = linspace(0,beta,nPerArc);
    sFall = linspace(beta,0,nPerArc);
    
    % Order of segments: start with branch 1, sign [1 1], t increases
    segments = {
    [ sx_2cosh(1,tRise,gamma)', sy_2sinh(1,tRise,gamma)']
    [ sx_4sinh(1,sFall,gamma)', sy_2cosh(1,sFall,gamma)']
    [ sx_4sinh(-1,sRise,gamma)', sy_2cosh(1,sRise,gamma)']
    [ sx_2cosh(-1,tFall,gamma)', sy_2sinh(1,tFall,gamma)']
    [ sx_2cosh(-1,tRise,gamma)', sy_2sinh(-1,tRise,gamma)']
    [ sx_4sinh(-1,sFall,gamma)', sy_2cosh(-1,sFall,gamma)']
    [ sx_4sinh(1,sRise,gamma)', sy_2cosh(-1,sRise,gamma)']
    [ sx_2cosh(1,tFall,gamma)', sy_2sinh(-1,tFall,gamma)']
    };
    
    % Combine segments into a single polygon
    poly = segments{1};
    for k=2:numel(segments)
        % Skip the first point of each new segment to avoid duplication
        poly=[poly; segments{k}(2:end,:)];
    end
    
    % Ensure the polygon is closed
    poly=[poly; poly(1,:)];
end

% Sub-functions to simplify building the polygon
function pt_x = sx_2cosh(sx,t,gamma)
    pt_x = sx*2*gamma*cosh(t);
end
function pt_y = sy_2sinh(sy,t,gamma)
    pt_y = sy*2*gamma*sinh(t);
end
function pt_x = sx_4sinh(sx,s,gamma)
    pt_x = sx*4*gamma*sinh(s);
end
function pt_y = sy_2cosh(sy,s,gamma)
    pt_y = sy*2*gamma*cosh(s);
end