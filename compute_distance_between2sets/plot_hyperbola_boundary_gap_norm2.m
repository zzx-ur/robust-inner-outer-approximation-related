%% Numerical and analytic distance for shrunk hyperbola boundaries
% Compare the minimum Euclidean distance between the two closed boundaries
% corresponding to gamma_2 = 1.0 and gamma_2 = 0.8:
%
%   B_gamma = {(x1, x2) | x1^2 - x2^2 <= 4*gamma^2,
%                        4*x2^2 - x1^2 <= 16*gamma^2 }.
%
% This script prints:
%   1. A full numerical boundary search over all boundary arcs
%   2. An analytic reduction for the active first-quadrant minimizer
%   3. A comparison between the two results

clear;
close all;
clc;

gammaOuter = 1.0;
gammaInner = 0.8;

fprintf('\n=== Minimum Distance Between Two Shrunk Hyperbola Boundaries ===\n');
fprintf('Outer gamma_2: %.6f\n', gammaOuter);
fprintf('Inner gamma_2: %.6f\n', gammaInner);
fprintf('Reference gap on the x-axis: %.12f\n', 2 * (gammaOuter - gammaInner));

[numericDist, numericOuterPoint, numericInnerPoint, numericDetails] = ...
    findMinDistanceBetweenBoundaries(gammaOuter, gammaInner);

[analyticDist, analyticOuterPoint, analyticInnerPoint, analyticDetails] = ...
    findAnalyticDistance(gammaOuter, gammaInner);

fprintf('\n--- Numerical Boundary Search ---\n');
fprintf('Minimum distance: %.15f\n', numericDist);
fprintf('Closest outer point: [%.15f, %.15f]\n', ...
    numericOuterPoint(1), numericOuterPoint(2));
fprintf('Closest inner point: [%.15f, %.15f]\n', ...
    numericInnerPoint(1), numericInnerPoint(2));
fprintf('Active outer arc: %s\n', numericDetails.outerArcName);
fprintf('Active inner arc: %s\n', numericDetails.innerArcName);

fprintf('\n--- Analytic Reduction ---\n');
fprintf('Assumed active geometry: outer H1 (+,+) arc to inner first-quadrant corner\n');
fprintf('lambda = gammaInner / gammaOuter = %.15f\n', analyticDetails.lambda);
fprintf('alpha = asinh(sqrt(5/3)) = %.15f\n', analyticDetails.alpha);
fprintf('Stationarity equation: sinh(2*t) = lambda * sinh(t + alpha)\n');
fprintf(['Equivalent quartic in u = exp(t): ' ...
    'u^4 - lambda*exp(alpha)*u^3 + lambda*exp(-alpha)*u - 1 = 0\n']);
fprintf('Substituted quartic: u^4 - %.15f*u^3 + %.15f*u - 1 = 0\n', ...
    analyticDetails.quarticA, analyticDetails.quarticB);
fprintf('Selected quartic root u*: %.15f\n', analyticDetails.uStar);
fprintf('t* = log(u*): %.15f\n', analyticDetails.tStar);
fprintf('Analytic outer point: [%.15f, %.15f]\n', ...
    analyticOuterPoint(1), analyticOuterPoint(2));
fprintf('Analytic inner point: [%.15f, %.15f]\n', ...
    analyticInnerPoint(1), analyticInnerPoint(2));
fprintf('Analytic distance: %.15f\n', analyticDist);
fprintf('Stationarity residual: %.3e\n', analyticDetails.stationarityResidual);

fprintf('\n--- Comparison ---\n');
fprintf('Absolute difference in distance: %.3e\n', abs(numericDist - analyticDist));
fprintf('Absolute difference in outer point: %.3e\n', ...
    norm(numericOuterPoint - analyticOuterPoint));
fprintf('Absolute difference in inner point: %.3e\n', ...
    norm(numericInnerPoint - analyticInnerPoint));

plotBoundaryComparison(gammaOuter, gammaInner, numericDist, ...
    numericOuterPoint, numericInnerPoint, analyticOuterPoint, analyticInnerPoint);

function [minDist, outerPoint, innerPoint, details] = ...
        findMinDistanceBetweenBoundaries(gammaOuter, gammaInner)
    outerArcs = createBoundaryArcs(gammaOuter);
    innerArcs = createBoundaryArcs(gammaInner);

    bestDist2 = inf;
    bestOuterPoint = [nan; nan];
    bestInnerPoint = [nan; nan];
    bestDetails = struct('outerArcName', '', 'innerArcName', '', ...
                         'outerParameter', nan, 'innerParameter', nan);

    for i = 1:numel(outerArcs)
        for j = 1:numel(innerArcs)
            [dist2, pOuter, pInner, tOuter, tInner] = ...
                minimizeDistanceBetweenArcs(outerArcs(i), innerArcs(j));

            if dist2 < bestDist2
                bestDist2 = dist2;
                bestOuterPoint = pOuter;
                bestInnerPoint = pInner;
                bestDetails.outerArcName = outerArcs(i).name;
                bestDetails.innerArcName = innerArcs(j).name;
                bestDetails.outerParameter = tOuter;
                bestDetails.innerParameter = tInner;
            end
        end
    end

    minDist = sqrt(bestDist2);
    outerPoint = bestOuterPoint;
    innerPoint = bestInnerPoint;
    details = bestDetails;
end

function [bestDist2, pOuter, pInner, tOuter, tInner] = ...
        minimizeDistanceBetweenArcs(outerArc, innerArc)
    nGrid = 61;
    outerGrid = linspace(outerArc.tMin, outerArc.tMax, nGrid);
    innerGrid = linspace(innerArc.tMin, innerArc.tMax, nGrid);

    bestDist2 = inf;
    tOuter = outerGrid(1);
    tInner = innerGrid(1);

    for i = 1:nGrid
        pO = outerArc.pointFcn(outerGrid(i));
        for j = 1:nGrid
            pI = innerArc.pointFcn(innerGrid(j));
            dist2 = squaredDistance(pO, pI);
            if dist2 < bestDist2
                bestDist2 = dist2;
                tOuter = outerGrid(i);
                tInner = innerGrid(j);
            end
        end
    end

    for iter = 1:25
        prevOuter = tOuter;
        prevInner = tInner;

        tOuter = fminbnd(@(t) squaredDistance(outerArc.pointFcn(t), ...
            innerArc.pointFcn(tInner)), outerArc.tMin, outerArc.tMax);
        tInner = fminbnd(@(t) squaredDistance(outerArc.pointFcn(tOuter), ...
            innerArc.pointFcn(t)), innerArc.tMin, innerArc.tMax);

        if max(abs([tOuter - prevOuter, tInner - prevInner])) < 1e-12
            break;
        end
    end

    pOuter = outerArc.pointFcn(tOuter);
    pInner = innerArc.pointFcn(tInner);
    bestDist2 = squaredDistance(pOuter, pInner);
end

function [dist, outerPoint, innerPoint, details] = ...
        findAnalyticDistance(gammaOuter, gammaInner)
    if gammaInner <= 0 || gammaOuter <= gammaInner
        error('Expected 0 < gammaInner < gammaOuter.');
    end

    lambda = gammaInner / gammaOuter;
    alpha = asinh(sqrt(5 / 3));
    innerCornerUnit = [sqrt(32 / 3); sqrt(20 / 3)];
    innerPoint = gammaInner * innerCornerUnit;

    coeffs = [1, -lambda * exp(alpha), 0, lambda * exp(-alpha), -1];
    uRoots = roots(coeffs);
    tol = 1e-10;
    mask = abs(imag(uRoots)) < tol & ...
           real(uRoots) >= 1 - tol & ...
           real(uRoots) <= exp(alpha) + tol;
    uCandidates = real(uRoots(mask));

    if isempty(uCandidates)
        error('No admissible quartic root was found in [1, exp(alpha)].');
    end

    tCandidates = [0; alpha; log(uCandidates(:))];
    bestDist2 = inf;
    bestOuterPoint = [nan; nan];
    bestT = nan;
    bestU = nan;

    for k = 1:numel(tCandidates)
        t = tCandidates(k);
        pOuter = gammaOuter * [2 * cosh(t); 2 * sinh(t)];
        dist2 = squaredDistance(pOuter, innerPoint);
        if dist2 < bestDist2
            bestDist2 = dist2;
            bestOuterPoint = pOuter;
            bestT = t;
            bestU = exp(t);
        end
    end

    outerPoint = bestOuterPoint;
    dist = sqrt(bestDist2);
    details = struct();
    details.lambda = lambda;
    details.alpha = alpha;
    details.quarticA = lambda * exp(alpha);
    details.quarticB = lambda * exp(-alpha);
    details.uStar = bestU;
    details.tStar = bestT;
    details.stationarityResidual = sinh(2 * bestT) - lambda * sinh(bestT + alpha);
    details.quarticCoefficients = coeffs;
end

function arcs = createBoundaryArcs(gamma)
    alpha = asinh(sqrt(5 / 3));
    beta = asinh(sqrt(2 / 3));

    arcs = repmat(struct('name', '', 'tMin', 0, 'tMax', 0, 'pointFcn', []), 8, 1);
    idx = 1;

    for sx = [1, -1]
        for sy = [1, -1]
            arcs(idx).name = sprintf('H1 (%+d, %+d)', sx, sy);
            arcs(idx).tMin = 0;
            arcs(idx).tMax = alpha;
            arcs(idx).pointFcn = @(t) [sx * 2 * gamma * cosh(t); ...
                                       sy * 2 * gamma * sinh(t)];
            idx = idx + 1;
        end
    end

    for sx = [1, -1]
        for sy = [1, -1]
            arcs(idx).name = sprintf('H2 (%+d, %+d)', sx, sy);
            arcs(idx).tMin = 0;
            arcs(idx).tMax = beta;
            arcs(idx).pointFcn = @(t) [sx * 4 * gamma * sinh(t); ...
                                       sy * 2 * gamma * cosh(t)];
            idx = idx + 1;
        end
    end
end

function dist2 = squaredDistance(p1, p2)
    diff = p1 - p2;
    dist2 = diff(1)^2 + diff(2)^2;
end

function plotBoundaryComparison(gammaOuter, gammaInner, minDist, ...
        numericOuterPoint, numericInnerPoint, analyticOuterPoint, analyticInnerPoint)
    figure('Name', 'Closed Boundary Distance for Shrunk Hyperbola Sets', ...
           'Position', [120, 120, 900, 760]);
    hold on;

    outerPoly = buildBoundaryPolygon(gammaOuter, 350);
    innerPoly = buildBoundaryPolygon(gammaInner, 350);

    patch('XData', outerPoly(:,1), 'YData', outerPoly(:,2), ...
          'FaceColor', [0.95, 0.85, 0.85], 'FaceAlpha', 0.45, ...
          'EdgeColor', 'none', 'HandleVisibility', 'off');
    patch('XData', innerPoly(:,1), 'YData', innerPoly(:,2), ...
          'FaceColor', [0.82, 0.88, 0.98], 'FaceAlpha', 0.75, ...
          'EdgeColor', 'none', 'HandleVisibility', 'off');

    plotBoundary(gammaOuter, [0.80, 0.10, 0.10], '-', 2.2);
    plotBoundary(gammaInner, [0.10, 0.35, 0.80], '--', 2.2);

    plot([numericOuterPoint(1), numericInnerPoint(1)], ...
        [numericOuterPoint(2), numericInnerPoint(2)], ...
        'k-', 'LineWidth', 2.5, 'HandleVisibility', 'off');
    plot(numericOuterPoint(1), numericOuterPoint(2), 'o', ...
        'Color', [0.80, 0.10, 0.10], 'MarkerFaceColor', [0.80, 0.10, 0.10], ...
        'MarkerSize', 7, 'HandleVisibility', 'off');
    plot(numericInnerPoint(1), numericInnerPoint(2), 'o', ...
        'Color', [0.10, 0.35, 0.80], 'MarkerFaceColor', [0.10, 0.35, 0.80], ...
        'MarkerSize', 7, 'HandleVisibility', 'off');

    plot(analyticOuterPoint(1), analyticOuterPoint(2), 'x', ...
        'Color', [0.00, 0.45, 0.15], 'LineWidth', 2.2, ...
        'MarkerSize', 10, 'HandleVisibility', 'off');
    plot(analyticInnerPoint(1), analyticInnerPoint(2), 'x', ...
        'Color', [0.45, 0.10, 0.60], 'LineWidth', 2.2, ...
        'MarkerSize', 10, 'HandleVisibility', 'off');

    hOuter = plot(nan, nan, '-', 'Color', [0.80, 0.10, 0.10], 'LineWidth', 2.2);
    hInner = plot(nan, nan, '--', 'Color', [0.10, 0.35, 0.80], 'LineWidth', 2.2);
    hSeg = plot(nan, nan, 'k-', 'LineWidth', 2.5);
    hNum = plot(nan, nan, 'o', 'Color', [0.15, 0.15, 0.15], ...
        'MarkerFaceColor', [0.15, 0.15, 0.15], 'MarkerSize', 7);
    hAna = plot(nan, nan, 'x', 'Color', [0.00, 0.45, 0.15], ...
        'LineWidth', 2.2, 'MarkerSize', 10);

    legend([hOuter, hInner, hSeg, hNum, hAna], ...
        {sprintf('Boundary for \\gamma_2 = %.1f', gammaOuter), ...
         sprintf('Boundary for \\gamma_2 = %.1f', gammaInner), ...
         sprintf('Numerical minimum distance = %.6f', minDist), ...
         'Numerical closest points', ...
         'Analytic closest points'}, ...
        'Location', 'northoutside', 'Interpreter', 'tex', 'FontSize', 12);

    axis equal;
    grid on;
    box on;
    xlabel('$x_1$', 'Interpreter', 'latex', 'FontSize', 15, 'FontWeight', 'bold');
    ylabel('$x_2$', 'Interpreter', 'latex', 'FontSize', 15, 'FontWeight', 'bold');
    title(sprintf('Minimum closed-boundary distance = %.6f', minDist), ...
        'FontSize', 16, 'FontWeight', 'bold');

    padding = 0.35;
    xLim = max(abs(outerPoly(:,1))) + padding;
    yLim = max(abs(outerPoly(:,2))) + padding;
    xlim([-xLim, xLim]);
    ylim([-yLim, yLim]);

    text(0.02, 0.02, sprintf(['Numerical outer: [%.4f, %.4f]\\n' ...
        'Numerical inner: [%.4f, %.4f]\\n' ...
        'Analytic outer: [%.4f, %.4f]\\n' ...
        'Analytic inner: [%.4f, %.4f]'], ...
        numericOuterPoint(1), numericOuterPoint(2), ...
        numericInnerPoint(1), numericInnerPoint(2), ...
        analyticOuterPoint(1), analyticOuterPoint(2), ...
        analyticInnerPoint(1), analyticInnerPoint(2)), ...
        'Units', 'normalized', 'VerticalAlignment', 'bottom', 'FontSize', 11, ...
        'BackgroundColor', 'w', 'Margin', 8);

    hold off;
end

function plotBoundary(gamma, color, lineStyle, lineWidth)
    alpha = asinh(sqrt(5 / 3));
    beta = asinh(sqrt(2 / 3));
    t1 = linspace(0, alpha, 400);
    t2 = linspace(0, beta, 400);

    for sx = [1, -1]
        for sy = [1, -1]
            p1 = [sx * 2 * gamma * cosh(t1); sy * 2 * gamma * sinh(t1)];
            plot(p1(1,:), p1(2,:), 'Color', color, ...
                'LineStyle', lineStyle, 'LineWidth', lineWidth, ...
                'HandleVisibility', 'off');

            p2 = [sx * 4 * gamma * sinh(t2); sy * 2 * gamma * cosh(t2)];
            plot(p2(1,:), p2(2,:), 'Color', color, ...
                'LineStyle', lineStyle, 'LineWidth', lineWidth, ...
                'HandleVisibility', 'off');
        end
    end
end

function poly = buildBoundaryPolygon(gamma, nPerArc)
    alpha = asinh(sqrt(5 / 3));
    beta = asinh(sqrt(2 / 3));

    tRise = linspace(0, alpha, nPerArc);
    tFall = linspace(alpha, 0, nPerArc);
    sRise = linspace(0, beta, nPerArc);
    sFall = linspace(beta, 0, nPerArc);

    segments = {
        [ 2 * gamma * cosh(tRise)',   2 * gamma * sinh(tRise)']
        [ 4 * gamma * sinh(sFall)',   2 * gamma * cosh(sFall)']
        [-4 * gamma * sinh(sRise)',   2 * gamma * cosh(sRise)']
        [-2 * gamma * cosh(tFall)',   2 * gamma * sinh(tFall)']
        [-2 * gamma * cosh(tRise)',  -2 * gamma * sinh(tRise)']
        [-4 * gamma * sinh(sFall)',  -2 * gamma * cosh(sFall)']
        [ 4 * gamma * sinh(sRise)',  -2 * gamma * cosh(sRise)']
        [ 2 * gamma * cosh(tFall)',  -2 * gamma * sinh(tFall)']
    };

    poly = segments{1};
    for k = 2:numel(segments)
        poly = [poly; segments{k}(2:end,:)]; %#ok<AGROW>
    end
    poly = [poly; poly(1,:)];
end
