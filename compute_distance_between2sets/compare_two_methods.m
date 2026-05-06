%% Compare numerical sampling vs optimization-based L_inf distance
clear; close all; clc;

gammaOuter = 1.0;
gammaInner = 0.8;

fprintf('\n========================================\n');
fprintf('  对比两种方法的 L∞距离计算结果\n');
fprintf('========================================\n\n');

%% 方法 1: 纯数值采样 (norm_infini.m)
fprintf('--- 方法 1: 纯数值采样 (400 点/弧) ---\n');
tic
[distInf_sample, outerPoint_sample, innerPoint_sample] = findMinLinfDistance(gammaOuter, gammaInner);
time_sample = toc;
fprintf('L_inf distance: %.15f\n', distInf_sample);
fprintf('Outer point: [%.15f, %.15f]\n', outerPoint_sample(1), outerPoint_sample(2));
fprintf('Inner point: [%.15f, %.15f]\n', innerPoint_sample(1), innerPoint_sample(2));
fprintf('计算时间：%.4f 秒\n\n', time_sample);

%% 方法 2: 优化方法 (optimi_solving_norminfini.m)
fprintf('--- 方法 2: fmincon 优化方法 ---\n');
tic
[distInf_optim, outerPoint_optim, innerPoint_optim, exitflag] = findExactLinfDistance(gammaOuter, gammaInner);
time_optim = toc;
fprintf('L_inf distance: %.15f\n', distInf_optim);
fprintf('Outer point: [%.15f, %.15f]\n', outerPoint_optim(1), outerPoint_optim(2));
fprintf('Inner point: [%.15f, %.15f]\n', innerPoint_optim(1), innerPoint_optim(2));
fprintf('Exit flag: %d\n', exitflag);
fprintf('计算时间：%.4f 秒\n\n', time_optim);

%% 精度对比
fprintf('--- 精度对比 ---\n');
fprintf('距离绝对误差：%.15e\n', abs(distInf_sample - distInf_optim));
fprintf('距离相对误差：%.15e%%\n', abs(distInf_sample - distInf_optim)/distInf_optim * 100);
fprintf('外点位置误差：%.15e\n', norm(outerPoint_sample - outerPoint_optim));
fprintf('内点位置误差：%.15e\n', norm(innerPoint_sample - innerPoint_optim));
fprintf('采样点数量：外层 %d 点，内层 %d 点\n', size(sampleBoundary(gammaOuter, 400),1), size(sampleBoundary(gammaInner, 400),1));
fprintf('优化变量维度：%d (t_outer, t_inner, d)\n\n', 3);

%% 可视化对比
figure('Position',[100 100 1200 500]);

% 左图：采样方法
subplot(1,2,1);
hold on;
plotResult(gammaOuter, gammaInner, distInf_sample, outerPoint_sample, innerPoint_sample, ...
    '数值采样方法', 'r', 'b');
title(sprintf('数值采样法 (d=%.6f)', distInf_sample));

% 右图：优化方法
subplot(1,2,2);
hold on;
plotResult(gammaOuter, gammaInner, distInf_optim, outerPoint_optim, innerPoint_optim, ...
    '优化方法', 'r', 'b');
title(sprintf('fmincon 优化法 (d=%.6f, exitflag=%d)', distInf_optim, exitflag));

%% 不同采样密度的收敛性分析
fprintf('--- 采样密度收敛性分析 ---\n');
sampling_sizes = [20, 50, 100, 200, 400, 800];
distances = zeros(size(sampling_sizes));
errors = zeros(size(sampling_sizes));
times = zeros(size(sampling_sizes));

for i = 1:length(sampling_sizes)
    n = sampling_sizes(i);
    tic
    [d, ~, ~] = findMinLinfDistance(gammaOuter, gammaInner, n);
    times(i) = toc;
    distances(i) = d;
    errors(i) = abs(d - distInf_optim);
    
    fprintf('n=%3d: distance=%.12f, 误差=%.3e, 时间=%.4f 秒\n', ...
        n, d, errors(i), times(i));
end

figure('Position',[120 120 900 400]);
subplot(2,1,1);
semilogy(sampling_sizes, errors, 'bo-', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('每条弧的采样点数');
ylabel('与优化方法的误差 (对数坐标)');
title('采样密度收敛性');

subplot(2,1,2);
plot(sampling_sizes, times, 'rs-', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('每条弧的采样点数');
ylabel('计算时间 (秒)');
title('计算复杂度');

%% 辅助函数
function plotResult(gammaOuter, gammaInner, distInf, outerPoint, innerPoint, titleStr, colorOuter, colorInner)
    outerPoly = buildBoundaryPolygon(gammaOuter, 350);
    innerPoly = buildBoundaryPolygon(gammaInner, 350);
    
    patch(outerPoly(:,1),outerPoly(:,2),[0.95 0.85 0.85],...
          'FaceAlpha',0.45,'EdgeColor','none');
    patch(innerPoly(:,1),innerPoly(:,2),[0.82 0.88 0.98],...
          'FaceAlpha',0.75,'EdgeColor','none');
    
    plotBoundary(gammaOuter,[0.80 0.10 0.10],'-',2.2);
    plotBoundary(gammaInner,[0.10 0.35 0.80],'--',2.2);
    
    plot(outerPoint(1),outerPoint(2),'ro','MarkerFaceColor','r','MarkerSize',7);
    plot(innerPoint(1),innerPoint(2),'bo','MarkerFaceColor','b','MarkerSize',7);
    
    delta = distInf;
    cx = innerPoint(1);
    cy = innerPoint(2);
    
    rectangle('Position',[cx-delta,cy-delta,2*delta,2*delta],...
              'EdgeColor','k','LineWidth',2.5);
    
    axis equal; grid on; box on;
    xlabel('x_1'); ylabel('x_2');
end

function pts = sampleBoundary(gamma,n)
    alpha = asinh(sqrt(5/3));
    beta  = asinh(sqrt(2/3));
    
    t1 = linspace(0,alpha,n);
    t2 = linspace(0,beta,n);
    
    pts = [];
    for sx = [1 -1]
        for sy = [1 -1]
            p1 = [sx*2*gamma*cosh(t1)', sy*2*gamma*sinh(t1)'];
            p2 = [sx*4*gamma*sinh(t2)', sy*2*gamma*cosh(t2)'];
            pts = [pts; p1; p2];
        end
    end
end

function [minDist, outerPoint, innerPoint] = findMinLinfDistance(gammaOuter, gammaInner, n)
    if nargin < 3
        n = 400;
    end
    
    outerPts = sampleBoundary(gammaOuter, n);
    innerPts = sampleBoundary(gammaInner, n);
    
    minDist = inf;
    
    for i = 1:size(outerPts,1)
        for j = 1:size(innerPts,1)
            d = max(abs(outerPts(i,:) - innerPts(j,:)));
            if d < minDist
                minDist = d;
                outerPoint = outerPts(i,:);
                innerPoint = innerPts(j,:);
            end
        end
    end
end

function [minDist, optOuterPt, optInnerPt, exitflag] = findExactLinfDistance(gammaOuter, gammaInner)
    nCoarse = 50; 
    [outerPts, outerMeta] = sampleBoundaryMeta(gammaOuter, nCoarse);
    [innerPts, innerMeta] = sampleBoundaryMeta(gammaInner, nCoarse);
    
    minDistCoarse = inf;
    idxOut = 1; idxIn = 1;
    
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
    
    mOut = outerMeta(idxOut, :);
    mIn  = innerMeta(idxIn, :);
    
    X0 = [mOut(1), mIn(1), minDistCoarse];
    
    alpha = asinh(sqrt(5/3));
    beta  = asinh(sqrt(2/3));
    
    ub_t_out = ifelse(mOut(2) == 1, alpha, beta);
    ub_t_in  = ifelse(mIn(2) == 1, alpha, beta);
    
    lb = [0, 0, 0];
    ub = [ub_t_out, ub_t_in, inf];
    
    objFun = @(X) X(3);
    nonlcon = @(X) linfConstraints(X, gammaOuter, gammaInner, mOut, mIn);
    
    options = optimoptions('fmincon', 'Display', 'off', ...
                           'Algorithm', 'sqp', ...
                           'OptimalityTolerance', 1e-12, ...
                           'StepTolerance', 1e-12, ...
                           'ConstraintTolerance', 1e-12);
                       
    [X_opt, fval, exitflag] = fmincon(objFun, X0, [], [], [], [], lb, ub, nonlcon, options);
    
    minDist = fval;
    optOuterPt = getPointFromMeta(gammaOuter, X_opt(1), mOut);
    optInnerPt = getPointFromMeta(gammaInner, X_opt(2), mIn);
end

function [c, ceq] = linfConstraints(X, gOut, gIn, mOut, mIn)
    t_out = X(1); t_in = X(2); d = X(3);
    pOut = getPointFromMeta(gOut, t_out, mOut);
    pIn  = getPointFromMeta(gIn,  t_in,  mIn);
    dx = abs(pOut(1) - pIn(1));
    dy = abs(pOut(2) - pIn(2));
    c = [dx - d; dy - d];
    ceq = [];
end

function pt = getPointFromMeta(gamma, t, meta)
    arcType = meta(2); sx = meta(3); sy = meta(4);
    if arcType == 1
        pt = [sx * 2 * gamma * cosh(t), sy * 2 * gamma * sinh(t)];
    else
        pt = [sx * 4 * gamma * sinh(t), sy * 2 * gamma * cosh(t)];
    end
end

function res = ifelse(condition, trueVal, falseVal)
    if condition
        res = trueVal;
    else
        res = falseVal;
    end
end

function [pts, meta] = sampleBoundaryMeta(gamma, n)
    alpha = asinh(sqrt(5/3));
    beta  = asinh(sqrt(2/3));
    
    t1 = linspace(0, alpha, n)';
    t2 = linspace(0, beta, n)';
    
    pts = [];
    meta = [];
    
    for sx = [1 -1]
        for sy = [1 -1]
            p1 = [sx * 2 * gamma * cosh(t1), sy * 2 * gamma * sinh(t1)];
            m1 = [t1, repmat(1, n, 1), repmat(sx, n, 1), repmat(sy, n, 1)];
            
            p2 = [sx * 4 * gamma * sinh(t2), sy * 2 * gamma * cosh(t2)];
            m2 = [t2, repmat(2, n, 1), repmat(sx, n, 1), repmat(sy, n, 1)];
            
            pts = [pts; p1; p2];
            meta = [meta; m1; m2];
        end
    end
end

function plotBoundary(gamma,color,lineStyle,lineWidth)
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
    alpha = asinh(sqrt(5/3));
    beta = asinh(sqrt(2/3));
    
    tRise = linspace(0,alpha,nPerArc);
    tFall = linspace(alpha,0,nPerArc);
    sRise = linspace(0,beta,nPerArc);
    sFall = linspace(beta,0,nPerArc);
    
    segments = {
    [ 2*gamma*cosh(tRise)',  2*gamma*sinh(tRise)']
    [ 4*gamma*sinh(sFall)',  2*gamma*cosh(sFall)']
    [-4*gamma*sinh(sRise)',  2*gamma*cosh(sRise)']
    [-2*gamma*cosh(tFall)',  2*gamma*sinh(tFall)']
    [-2*gamma*cosh(tRise)', -2*gamma*sinh(tRise)']
    [-4*gamma*sinh(sFall)', -2*gamma*cosh(sFall)']
    [ 4*gamma*sinh(sRise)', -2*gamma*cosh(sRise)']
    [ 2*gamma*cosh(tFall)', -2*gamma*sinh(tFall)']
    };
    
    poly = segments{1};
    for k=2:numel(segments)
        poly=[poly; segments{k}(2:end,:)];
    end
    
    poly=[poly; poly(1,:)];
end
