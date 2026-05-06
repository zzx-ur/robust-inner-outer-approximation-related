classdef KInvariant
    % KInvariant - 标称收缩 K-不变集计算类
    %
    % 该类基于无扰动模型进行前驱迭代计算。给定:
    %   1. 大离散化区域 (由 StateSpace.bound 定义)
    %   2. 原始状态约束 X
    %   3. 收缩状态约束 alpha_x X
    %   4. 原始候选集合 K
    %   5. 收缩候选集合 alpha_k K
    %
    % 算法在收缩状态约束 alpha_x X 内，寻找所有可以在有限步内
    % 到达收缩候选集合 alpha_k K 的状态；当这些状态覆盖原始候选集合 K
    % 时停止。
    %
    % 收缩规则:
    %   - 仅对指定维度收缩，默认仅收缩第 1、2 维
    %   - 候选 box 采用按原点的轴对齐缩放
    %   - 非线性状态约束采用逆缩放判定:
    %       x in alpha_x X  <=>  scale^{-1}(x) in X
    
    properties (SetAccess = private)
        % 标称系统模型
        sysModel
        
        % 状态空间
        stateSpace
        
        % 控制模式矩阵 [n_u x n_modes]
        modes
        
        % 大离散化区域 [n_dim x 2]
        discretizationRegion
        
        % 原始状态约束函数 @(x) -> boolean
        stateConstraint
        
        % 收缩状态约束函数 @(x) -> boolean
        contractedStateConstraint
        
        % 原始候选集区域 [n_dim x 2]
        candidateRegion
        
        % 收缩候选集区域 [n_dim x 2]
        contractedCandidateRegion
        
        % 状态约束收缩系数
        stateContraction
        
        % 候选集收缩系数
        candidateContraction
        
        % 收缩作用维度
        shrinkDims
        
        % 原始候选集内的状态索引
        candidateStates
        
        % 收缩候选集内的状态索引
        contractedCandidateStates
        
        % 满足原始状态约束的状态索引
        constrainedStates
        
        % 满足收缩状态约束的状态索引
        contractedConstrainedStates
        
        % 原始候选集掩码
        candidateMask
        
        % 收缩候选集掩码
        contractedCandidateMask
        
        % 原始状态约束掩码
        constrainedMask
        
        % 收缩状态约束掩码
        contractedConstrainedMask
        
        % 标称可达集值 (到达收缩候选集的步数)
        reachSetNominal
        
        % 控制器映射 (状态 -> 模式索引)
        controllers
        
        % 收敛时的迭代步数
        iterations
        
        % 是否收敛
        converged
        
        % 收敛消息
        message
    end
    
    methods
        function obj = KInvariant(sysModel, stateSpace, modes, candidateRegion, options)
            % KInvariant 构造函数
            %
            % 输入:
            %   sysModel        - nominalcontractivity.SystemModel 对象
            %   stateSpace      - symctrl.StateSpace 对象
            %   modes           - 控制模式矩阵 [n_u x n_modes]
            %   candidateRegion - 原始候选集 K 的 box [n_dim x 2]
            %   options         - 可选参数结构体
            %       .stateConstraint      - 原始状态约束 X
            %       .stateContraction     - 状态约束收缩系数 alpha_x
            %       .candidateContraction - 候选集收缩系数 alpha_k
            %       .shrinkDims           - 收缩维度，默认 [1 2]
            %       .maxIter              - 最大迭代次数
            %       .verbose              - 是否显示进度
            
            arguments
                sysModel
                stateSpace
                modes
                candidateRegion
                options.stateConstraint = []
                options.stateContraction = 1.0
                options.candidateContraction = 1.0
                options.shrinkDims = [1 2]
                options.maxIter = 1000
                options.verbose = true
            end
            
            obj.sysModel = sysModel;
            obj.stateSpace = stateSpace;
            obj.modes = modes;
            obj.discretizationRegion = stateSpace.bound;
            obj.stateConstraint = options.stateConstraint;
            obj.stateContraction = options.stateContraction;
            obj.candidateContraction = options.candidateContraction;
            obj.shrinkDims = unique(options.shrinkDims(:)');
            obj.candidateRegion = candidateRegion;
            
            obj.validateSettings();
            
            obj.contractedStateConstraint = nominalcontractivity.KInvariant.makeContractedConstraint( ...
                obj.stateConstraint, obj.stateContraction, obj.shrinkDims);
            obj.contractedCandidateRegion = obj.shrinkRegion(candidateRegion, obj.candidateContraction);
            
            obj.validateCandidateRegions();
            
            obj.candidateStates = stateSpace.regionToStates(obj.candidateRegion);
            obj.contractedCandidateStates = stateSpace.regionToStates(obj.contractedCandidateRegion);
            obj.candidateMask = nominalcontractivity.KInvariant.statesToMask(stateSpace.n_states, obj.candidateStates);
            obj.contractedCandidateMask = nominalcontractivity.KInvariant.statesToMask(stateSpace.n_states, obj.contractedCandidateStates);
            
            obj.constrainedStates = obj.computeConstraintStates(obj.stateConstraint, '原始状态约束', options.verbose);
            obj.contractedConstrainedStates = obj.computeConstraintStates(obj.contractedStateConstraint, '收缩状态约束', options.verbose);
            obj.constrainedMask = nominalcontractivity.KInvariant.statesToMask(stateSpace.n_states, obj.constrainedStates);
            obj.contractedConstrainedMask = nominalcontractivity.KInvariant.statesToMask(stateSpace.n_states, obj.contractedConstrainedStates);
            
            obj.warnIfCandidateOutsideContractedConstraint(options.verbose);
            
            [obj.reachSetNominal, obj.controllers, ...
             obj.iterations, obj.converged, obj.message] = ...
                obj.computeKInvariant(options.maxIter, options.verbose);
        end
        
        function states = computeConstraintStates(obj, constraintFcn, label, verbose)
            % 计算满足给定约束的状态
            
            if isempty(constraintFcn)
                states = (1:obj.stateSpace.n_states)';
                if verbose
                    fprintf('%s未设置，默认全部 %d 个状态有效。\n', label, obj.stateSpace.n_states);
                end
                return;
            end
            
            if verbose
                fprintf('计算%s...\n', label);
            end
            
            n_states = obj.stateSpace.n_states;
            validMask = false(n_states, 1);
            
            for q = 1:n_states
                x = obj.stateSpace.stateToCoord(q);
                if constraintFcn(x)
                    validMask(q) = true;
                end
            end
            
            states = find(validMask);
            
            if verbose
                fprintf('  - %s状态数: %d/%d (%.1f%%)\n', ...
                    label, length(states), n_states, 100 * length(states) / n_states);
            end
        end
        
        function [reachNominal, ctrl, iter, success, msg] = ...
                computeKInvariant(obj, maxIter, verbose)
            % 计算标称收缩 K-不变集
            
            n_states = obj.stateSpace.n_states;
            n_modes = size(obj.modes, 2);
            
            if verbose
                fprintf('正在构建标称符号模型 (共 %d 个状态)...\n', n_states);
            end
            [DeltaNominal, validStates] = obj.buildTransitionModel(n_states, n_modes, verbose);
            
            if any(~validStates(obj.contractedCandidateStates))
                warning('部分收缩候选集状态没有满足收缩状态约束的有效转移。');
            end
            
            reachNominal = inf(n_states, 1);
            ctrl = zeros(n_states, 1);
            
            isTarget = obj.contractedCandidateMask;
            
            if verbose
                fprintf('开始迭代计算标称收缩 K-Invariant...\n');
            end
            
            success = false;
            msg = '';
            
            for iter = 1:maxIter
                newReachable = 0;
                
                for q = 1:n_states
                    if ~obj.contractedConstrainedMask(q) || reachNominal(q) ~= inf
                        continue;
                    end
                    
                    if ~validStates(q)
                        continue;
                    end
                    
                    for p = 1:n_modes
                        idx = (q - 1) * n_modes + p;
                        DelNominal = DeltaNominal(idx, :);
                        
                        if ~all(DelNominal)
                            continue;
                        end
                        
                        Q_succ = obj.getSuccessorStates(DelNominal(1), DelNominal(2));
                        
                        allSuccReachable = true;
                        for qs = Q_succ
                            if ~isTarget(qs) && reachNominal(qs) > iter - 1
                                allSuccReachable = false;
                                break;
                            end
                        end
                        
                        if allSuccReachable
                            reachNominal(q) = iter;
                            ctrl(q) = p;
                            newReachable = newReachable + 1;
                            break;
                        end
                    end
                end
                
                candidateCovered = all(reachNominal(obj.candidateMask) ~= inf);
                
                if candidateCovered
                    success = true;
                    msg = sprintf('收敛成功! 迭代 %d 步，未收缩候选集已被标称可达集覆盖。', iter);
                    if verbose
                        fprintf('%s\n', msg);
                    end
                    break;
                end
                
                if newReachable == 0
                    msg = '标称可达集停止扩展，未收缩候选集无法被完全覆盖。';
                    if verbose
                        fprintf('警告: %s\n', msg);
                    end
                    break;
                end
                
                if verbose
                    coveredCount = sum(reachNominal(obj.candidateMask) ~= inf);
                    totalCount = nnz(obj.candidateMask);
                    fprintf('迭代 %d: 新增 %d 个可达状态, 候选集覆盖率 %.1f%% (%d/%d)\n', ...
                        iter, newReachable, 100 * coveredCount / totalCount, coveredCount, totalCount);
                end
            end
            
            if iter >= maxIter && ~success
                msg = sprintf('达到最大迭代次数 %d。', maxIter);
                if verbose
                    fprintf('警告: %s\n', msg);
                end
            end
        end
        
        function [DeltaNominal, validStates] = buildTransitionModel(obj, n_states, n_modes, verbose)
            % 构建标称状态转移模型
            
            if nargin < 4
                verbose = false;
            end
            
            DeltaNominal = zeros(n_states * n_modes, 2);
            validStates = false(n_states, 1);
            
            ss = obj.stateSpace;
            model = obj.sysModel;
            d_x = ss.d_x;
            progressInterval = max(1, floor(n_states / 20));
            
            for q = 1:n_states
                if verbose && (mod(q, progressInterval) == 0 || q == n_states)
                    fprintf('  构建进度: %d/%d (%.1f%%)\n', q, n_states, 100 * q / n_states);
                end
                
                if ~obj.contractedConstrainedMask(q)
                    continue;
                end
                
                x_c = ss.stateToCoord(q);
                
                for p = 1:n_modes
                    u = obj.modes(:, p);
                    idx = (q - 1) * n_modes + p;
                    
                    [x_min, x_max] = model.reachSetNominal(x_c, u, d_x);
                    x_min = ss.correctAngle(x_min);
                    x_max = ss.correctAngle(x_max);
                    
                    if ~ss.isInBound([x_min, x_max])
                        continue;
                    end
                    
                    min_succ = ss.coordToState(x_min, 0);
                    max_succ = ss.coordToState(x_max, 1);
                    Q_succ = obj.getSuccessorStates(min_succ, max_succ);
                    
                    if ~all(obj.contractedConstrainedMask(Q_succ))
                        continue;
                    end
                    
                    DeltaNominal(idx, :) = [min_succ, max_succ];
                    validStates(q) = true;
                end
            end
        end
        
        function Q_succ = getSuccessorStates(obj, minState, maxState)
            % 获取状态范围内的所有后继状态
            
            ss = obj.stateSpace;
            Imin = ss.stateToIndex(minState);
            Imax = ss.stateToIndex(maxState);
            angleDim = ss.n_dim;
            
            if Imin(angleDim) <= Imax(angleDim)
                Q_succ = ss.indexBoxToStates(Imin, Imax)';
                return;
            end
            
            ImaxFirst = Imax;
            ImaxFirst(angleDim) = ss.n_x(angleDim);
            IminSecond = Imin;
            IminSecond(angleDim) = 1;
            
            Q1 = ss.indexBoxToStates(Imin, ImaxFirst);
            Q2 = ss.indexBoxToStates(IminSecond, Imax);
            Q_succ = unique([Q1; Q2])';
        end
        
        function u = getControl(obj, x)
            % 获取给定状态的控制输入
            
            q = obj.stateSpace.coordToState(x, 0);
            modeIdx = obj.controllers(q);
            
            if modeIdx == 0 || obj.reachSetNominal(q) == inf
                u = [];
                warning('状态不在当前标称可达集内。');
                return;
            end
            
            u = obj.modes(:, modeIdx);
        end
        
        function stepsToTarget = getStepsToTarget(obj, x)
            % 获取从给定状态到收缩候选集的步数
            
            q = obj.stateSpace.coordToState(x, 0);
            if obj.contractedCandidateMask(q)
                stepsToTarget = 0;
            else
                stepsToTarget = obj.reachSetNominal(q);
            end
        end
        
        function trajectory = simulate(obj, x0, maxSteps)
            % 从初始状态模拟标称闭环轨迹
            
            arguments
                obj
                x0
                maxSteps = 100
            end
            
            trajectory.x = x0;
            trajectory.u = [];
            trajectory.success = false;
            
            x = x0;
            
            for step = 1:maxSteps
                q = obj.stateSpace.coordToState(x, 0);
                if obj.contractedCandidateMask(q)
                    trajectory.success = true;
                    break;
                end
                
                u = obj.getControl(x);
                if isempty(u)
                    warning('轨迹在步骤 %d 中断: 当前状态没有可用控制。', step);
                    break;
                end
                
                x_next = obj.sysModel.stepNominal(x, u);
                x_next = obj.stateSpace.correctAngle(x_next);
                
                trajectory.x = [trajectory.x, x_next];
                trajectory.u = [trajectory.u, u];
                
                x = x_next;
            end
        end
        
        function stats = getStatistics(obj)
            % 获取统计信息
            
            stats.totalStates = obj.stateSpace.n_states;
            stats.constrainedStatesCount = length(obj.constrainedStates);
            stats.contractedConstrainedStatesCount = length(obj.contractedConstrainedStates);
            stats.candidateStatesCount = length(obj.candidateStates);
            stats.contractedCandidateStatesCount = length(obj.contractedCandidateStates);
            stats.reachableNominalCount = sum(obj.reachSetNominal ~= inf);
            stats.candidateCoverage = sum(obj.reachSetNominal(obj.candidateMask) ~= inf) / ...
                                      length(obj.candidateStates) * 100;
            stats.contractedCandidateCoverage = sum(obj.reachSetNominal(obj.contractedCandidateMask) ~= inf) / ...
                                                length(obj.contractedCandidateStates) * 100;
            stats.iterations = obj.iterations;
            stats.converged = obj.converged;
            stats.stateContraction = obj.stateContraction;
            stats.candidateContraction = obj.candidateContraction;
        end
        
        function save(obj, filepath)
            % 将对象保存到文件
            
            [dirPath, ~, ~] = fileparts(filepath);
            if ~isempty(dirPath) && ~exist(dirPath, 'dir')
                mkdir(dirPath);
            end
            
            kinv = obj; %#ok<NASGU>
            save(filepath, 'kinv', '-v7.3');
            fprintf('标称收缩 K-Invariant 已保存至: %s\n', filepath);
        end
    end
    
    methods (Static)
        function obj = load(filepath)
            % 从文件加载对象
            
            if ~exist(filepath, 'file')
                error('文件不存在: %s', filepath);
            end
            
            data = load(filepath, 'kinv');
            obj = data.kinv;
        end
        
        function constraintFcn = makeContractedConstraint(stateConstraint, factor, shrinkDims)
            % 基于原始约束构造收缩约束
            
            if isempty(stateConstraint)
                constraintFcn = [];
                return;
            end
            
            if factor == 1
                constraintFcn = stateConstraint;
                return;
            end
            
            constraintFcn = @(x) nominalcontractivity.KInvariant.evaluateContractedConstraint( ...
                x, stateConstraint, factor, shrinkDims);
        end
        
        function valid = evaluateContractedConstraint(x, stateConstraint, factor, shrinkDims)
            % 通过逆缩放判定收缩状态约束
            
            xScaled = x;
            xScaled(shrinkDims) = xScaled(shrinkDims) ./ factor;
            valid = stateConstraint(xScaled);
        end
        
        function mask = statesToMask(n_states, states)
            % 状态索引转逻辑掩码
            
            mask = false(n_states, 1);
            mask(states) = true;
        end
    end
    
    methods (Access = private)
        function validateSettings(obj)
            % 基本参数检查
            
            if obj.stateContraction <= 0 || obj.stateContraction > 1
                error('stateContraction 必须在区间 (0, 1] 内。');
            end
            
            if obj.candidateContraction <= 0 || obj.candidateContraction > 1
                error('candidateContraction 必须在区间 (0, 1] 内。');
            end
            
            if isempty(obj.shrinkDims)
                error('shrinkDims 不能为空。');
            end
            
            if any(obj.shrinkDims < 1) || any(obj.shrinkDims > obj.stateSpace.n_dim)
                error('shrinkDims 超出状态维度范围。');
            end
            
            if size(obj.candidateRegion, 1) ~= obj.stateSpace.n_dim || size(obj.candidateRegion, 2) ~= 2
                error('candidateRegion 必须是 [n_dim x 2] 的 box。');
            end
            
            if size(obj.modes, 1) ~= obj.sysModel.n_u
                error('modes 的行数必须与控制输入维度一致。');
            end
        end
        
        function validateCandidateRegions(obj)
            % 检查候选集及其收缩版本是否在离散化区域内
            
            if ~obj.stateSpace.isInBound(obj.candidateRegion)
                error('原始候选集超出大离散化区域。');
            end
            
            if ~obj.stateSpace.isInBound(obj.contractedCandidateRegion)
                error('收缩候选集超出大离散化区域。');
            end
        end
        
        function regionOut = shrinkRegion(obj, regionIn, factor)
            % 对 box 做按原点的轴对齐收缩
            
            regionOut = regionIn;
            regionOut(obj.shrinkDims, :) = factor * regionOut(obj.shrinkDims, :);
        end
        
        function warnIfCandidateOutsideContractedConstraint(obj, verbose)
            % 提示未收缩候选集是否完全包含于收缩状态约束
            
            outsideMask = obj.candidateMask & ~obj.contractedConstrainedMask;
            outsideCount = nnz(outsideMask);
            
            if outsideCount > 0
                warning(['未收缩候选集中有 %d 个离散状态不在收缩状态约束内，' ...
                    '当前收缩系数下可能无法完成覆盖。'], outsideCount);
            elseif verbose
                fprintf('未收缩候选集完全包含于收缩状态约束中。\n');
            end
        end
    end
end
