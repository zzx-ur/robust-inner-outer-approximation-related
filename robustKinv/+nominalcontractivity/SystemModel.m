classdef SystemModel
    % SystemModel - 标称系统动力学模型
    %
    % 该类只保留无扰动动力学接口，用于 nominal contractivity 计算。
    %
    % 用法:
    %   model = nominalcontractivity.SystemModel(F, JF_x, bound_u)
    %
    % 输入参数:
    %   F       - 无扰动系统动力学函数 F(x, u)
    %   JF_x    - F 对 x 的 Jacobian 边界函数 JF_x(u)
    %   bound_u - 控制边界 [n_u x 2] 矩阵
    
    properties (SetAccess = private)
        % 无扰动的系统动力学 x_next = F(x, u)
        F
        
        % F 对状态 x 的 Jacobian 矩阵边界
        JF_x
        
        % 控制输入边界 [n_u x 2]: [lb, ub]
        bound_u
        
        % 控制输入维度
        n_u
    end
    
    methods
        function obj = SystemModel(F, JF_x, bound_u)
            % SystemModel 构造函数
            
            obj.F = F;
            obj.JF_x = JF_x;
            obj.bound_u = bound_u;
            obj.n_u = size(bound_u, 1);
        end
        
        function x_next = stepNominal(obj, x, u)
            % 无扰动状态转移
            
            x_next = obj.F(x, u);
        end
        
        function [x_succ_min, x_succ_max] = reachSetNominal(obj, x_c, u, d_x)
            % 计算无扰动可达集过逼近
            
            x_succ_c = obj.F(x_c, u);
            d_x_succ = obj.JF_x(u) * d_x * 0.5;
            x_succ_min = x_succ_c - d_x_succ;
            x_succ_max = x_succ_c + d_x_succ;
        end
    end
    
    methods (Static)
        function model = createUnicycle(T, bound_u)
            % 创建独轮车标称模型
            %
            % 输入:
            %   T       - 采样时间
            %   bound_u - 控制边界 [2 x 2]
            
            F = @(x,u) [x(1) + T * u(1) * cos(x(3));...
                        x(2) + T * u(1) * sin(x(3));...
                        x(3) + T * u(2)];
            
            JF_x = @(u) [1 0 T * abs(u(1));...
                         0 1 T * abs(u(1));...
                         0 0 1];
            
            model = nominalcontractivity.SystemModel(F, JF_x, bound_u);
        end
    end
end
