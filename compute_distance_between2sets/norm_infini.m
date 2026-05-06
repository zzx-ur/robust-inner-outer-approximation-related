%% L_infinity distance between shrunk hyperbola boundaries + visualization
clear; close all; clc;

gammaOuter = 1.0;
gammaInner = 0.8;

[distInf, outerPoint, innerPoint] = findMinLinfDistance(gammaOuter, gammaInner);

fprintf('L_inf distance: %.12f\n', distInf);
fprintf('Outer point: [%.12f, %.12f]\n', outerPoint(1), outerPoint(2));
fprintf('Inner point: [%.12f, %.12f]\n', innerPoint(1), innerPoint(2));

plotLinfResult(gammaOuter, gammaInner, distInf, outerPoint, innerPoint);

%% ---------- compute L_inf distance ----------
function [minDist, outerPoint, innerPoint] = findMinLinfDistance(gammaOuter, gammaInner)

outerPts = sampleBoundary(gammaOuter, 400);
innerPts = sampleBoundary(gammaInner, 400);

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

%% ---------- boundary sampling ----------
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

%% ---------- plotting ----------
function plotLinfResult(gammaOuter, gammaInner, distInf, outerPoint, innerPoint)

figure('Position',[120 120 900 760]); hold on;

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

axis equal
grid on
box on
xlabel('x_1')
ylabel('x_2')
title(sprintf('L_{\\infty} distance = %.6f',distInf))

end

%% ---------- same boundary functions ----------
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