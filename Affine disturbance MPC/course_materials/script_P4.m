close all
clear all

% define the system model
A=[1 0.2;0 1];
B=[0;0.2];
C=[0.6 -0.2];
D=0;
E=[0.001;0.001];
barw=1;

%% LQR
n=size(A,2);
m=size(B,2);

% Weightings in the quadratic cost

Q=eye(n,n);%C'*C;%eye(n,n);
R=0.01*eye(m,m); % to be tuned
N=4; %3  %prediction horizon

[P,Ld,G] = dare(A,B,Q,R);

X_0 = [1;0]; % initial state x(0)
tsim=100;
w = 2*(round(rand(tsim,1))-0.5); %pert


%% Constraints Set
% set of disturbances
PertSet=Polyhedron([1;-1]); 

% Matrices de contraintes de la commande et de l'état 
Hx=[eye(n,n)
    -eye(n,n)];

Hu=[eye(m,m)
    -eye(m,m)];

Wx=1*ones(2*n,1);
Wu=0.1*ones(2*m,1);

SetX=Polyhedron(Hx,Wx);
SetU=Polyhedron(Hu,Wu);

Hf = Hx;
Wf = Wx;

%% MPC Problem affine disturbance policy
U_vect = sdpvar(repmat(m,1,N),repmat(1,1,N));
X_vect = sdpvar(repmat(n,1,N+1),repmat(1,1,N+1));
V_vect = sdpvar(repmat(m,1,N),repmat(1,1,N));

W = sdpvar(1,N);

for i=1:N
    for j=1:i-1
        %
        L(m*(i-1)+1:m*i,1+n*(j-1):n*j) = sdpvar(m,n); 
        %L{i,j} = sdpvar(repmat(m,1,N),repmat(n,1,N)) 
    end
end

constraints_MPC = [];
objective_MPC = 0;

% U_vect{k} = V_vect{k} + LijWj
for k = 1:N
    
    % State constraints
    constraints_MPC = [constraints_MPC, Hx*X_vect{k+1} <= Wx];
    % Perturbation constraints    
    constraints_MPC = [constraints_MPC, W(k)>=-1, W(k) <= 1];

    
    % Construct affine input U_vect{k} = V_vect{k} + sum(Lij*wj)
    LijWj = 0;
    for j=1:k-1 
        LijWj = LijWj + L(m*(i-1)+1:m*i,1+n*(j-1):n*j)*E*W(j); 
    end
    
    % Input constraints
    constraints_MPC = [constraints_MPC, Hu*(V_vect{k} + LijWj) <= Wu];
    
    % Dynamic constraints
    constraints_MPC = [constraints_MPC, X_vect{k+1} == A*X_vect{k} + B*(V_vect{k} + LijWj) + E*W(k)];

    % objective function to minimize
    objective_MPC = objective_MPC + (X_vect{k+1})'*Q*(X_vect{k+1}); 
    objective_MPC = objective_MPC + (V_vect{k} + LijWj)'*R*(V_vect{k} + LijWj);

end


%  Terminal constraints and cost 
% constraints_MPC = [constraints_MPC, Hf*X_vect{k+1}<=Wf];
objective_MPC = objective_MPC + (X_vect{N+1})'*P*(X_vect{N+1});

controller_affine_dist = optimizer(constraints_MPC,objective_MPC,[],X_vect{1},[V_vect{:}]);
% ops = sdpsettings('verbose',2,'solver','');%sdpsettings('solver','cplex')
% controller = optimizer(constraints_MPC, objective_MPC,ops,X_vect{1},[U_vect{:}]);
controller_affine_dist([1;0]) 

%% Comparison 
X_2 = [1;0]; % initial state %--> must belong to SetX
X_LQR = X_2;
Umem2 = [];
Umem_LQR =[];

for i = 1:tsim
    tic
    U2 = controller_affine_dist{X_2(:,end)};
    toc
    U_LQR = (-G)*X_LQR(:,end);

    X_2 = [X_2 A*X_2(:,end) + B*U2(1:m) + E*w(i) ];   
    X_LQR = [X_LQR A*X_LQR(:,end) + B*U_LQR + E*w(i) ];

    Umem2 = [Umem2 U2(1:m)];
    Umem_LQR = [Umem_LQR U_LQR];
end


%% Plot
figure
plot(Umem2(1,:))
hold on 
plot(Umem_LQR(1,:))
hold off
title("command")
grid
legend("U affine policy","U LQR")
axis tight

figure
subplot(2,1,1)
plot(X_2(1,:));
hold on
plot(X_LQR(1,:));
hold off
legend("X1 affine policy","X1 LQR")
grid
axis tight

subplot(2,1,2)
plot(X_2(2,:));
hold on
plot(X_LQR(2,:));
grid
title("state")
legend("X2 affine policy","X2 LQR")
axis tight


