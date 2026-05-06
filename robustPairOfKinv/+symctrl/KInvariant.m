classdef KInvariant
    % KInvariant - K-不变集计算类
    %
    % 该类计算鲁棒控制不变集(K-invariant set)。
    %
    % 核心算法:
    %   1. 初始化: smallerRegion为0步名义可达, biggerRegion为0步鲁棒可达
    %   2. 迭代扩展: 对于shrunkConstraint中的状态q和控制p:
    %      - 名义转移: q在控制p下到达前(k-1)步名义可达集
    %      - 鲁棒转移: 同一个(q,p)到达前(k-1)步鲁棒可达集且满足stateConstraint
    %      - 同时满足两个条件则记录q为第k步可达
    %   3. 收敛条件: biggerRegion中所有状态都在名义可达集中
    %   4. 边界状态扩展: 对于在stateConstraint但不在shrunkConstraint的状态:
    %      - 使用robust transition检查一步能到达的box
    %      - 如果box内所有状态的reachSetRobust都不是inf
    %      - 且 max(box内值) + 1 <= max(reachSetNominal)
    %      - 则更新该状态的reachSetRobust和controllers
    %
    % 五个集合:
    %   [1] Bounding Set     - 离散化总区域 (stateSpace.bound)
    %   [2] biggerRegion     - 鲁棒转移的初始目标 (较大)
    %   [3] smallerRegion    - 名义转移的初始目标 (较小)
    %   [4] stateConstraint  - 鲁棒转移的约束
    %   [5] shrunkConstraint - 名义转移的约束 (更严格)
    %
    % 用法:
    %   kinv = symctrl.KInvariant(sysModel, stateSpace, modes, biggerRegion, smallerRegion)
    %
    % 示例:
    %   model = symctrl.SystemModel.createUnicycle(1, bound_w, bound_u);
    %   ss = symctrl.StateSpace([-3 3; -3 3; -pi pi], [0.1; 0.1; 0.2]);
    %   modes = [0.5 0.5; 0 0.1];  % 两个控制模式
    %   bigger = [[-1;-1;-pi], [1;1;pi]];
    %   smaller = [[-0.6;-0.6;-pi], [0.6;0.6;pi]];
    %   kinv = symctrl.KInvariant(model, ss, modes, bigger, smaller);
    
    properties (SetAccess = private)
        % 系统模型
        sysModel
        
        % 状态空间
        stateSpace
        
        % 控制模式矩阵 [n_u x n_modes]
        modes
        
        % ===== 五个集合 =====
        % [1] Bounding Set - 离散化总区域 (通过 stateSpace.bound 获取)
        % [2] biggerRegion - 鲁棒转移的初始目标区域 (较大) [n_dim x 2]
        biggerRegion
        
        % [3] smallerRegion - 名义转移的初始目标区域 (较小) [n_dim x 2]
        smallerRegion
        
        % [4] stateConstraint - 鲁棒转移的约束函数 @(x) -> logical
        stateConstraint
        
        % [5] shrunkConstraint - 名义转移的约束函数 (更严格) @(x) -> logical
        shrunkConstraint
        
        % 约束缩小比例 (shrunkConstraint 相对于 stateConstraint 的缩放比例)
        shrinkRatioConstraint
        
        % biggerRegion内的所有状态索引
        biggerStates
        
        % smallerRegion内的所有状态索引
        smallerStates
        
        % 鲁棒可达集值 (到达biggerRegion的步数)
        reachSetRobust
        
        % 名义可达集值 (到达smallerRegion的步数)
        reachSetNominal
        
        % 控制器映射 (状态 -> 模式索引)
        controllers
        
        % 收敛时的迭代步数
        iterations
        
        % 是否收敛
        converged
        
        % 收敛消息
        message
        
        % 满足stateConstraint的状态索引
        constrainedStates
        
        % 满足shrunkConstraint的状态索引
        shrunkConstrainedStates
    end
    
    methods
        function obj = KInvariant(sysModel, stateSpace, modes, biggerRegion, smallerRegion, options)
            % KInvariant 构造函数
            %
            % 输入:
            %   sysModel       - SystemModel对象
            %   stateSpace     - StateSpace对象
            %   modes          - 控制模式矩阵 [n_u x n_modes]
            %   biggerRegion   - 鲁棒转移的初始目标 (较大) [n_dim x 2]
            %   smallerRegion  - 名义转移的初始目标 (较小) [n_dim x 2]
            %   options        - 可选参数结构体
            %       .maxIter           - 最大迭代次数 (默认 1000)
            %       .verbose           - 是否显示进度 (默认 true)
            %       .stateConstraint   - 鲁棒转移约束函数 @(x)->logical (默认 [])
            %       .shrunkConstraint  - 名义转移约束函数 @(x)->logical (默认 [])
            %
            % 五个集合:
            %   [1] Bounding Set     - 离散化总区域 (stateSpace.bound)
            %   [2] biggerRegion     - 鲁棒转移的初始目标
            %   [3] smallerRegion    - 名义转移的初始目标
            %   [4] stateConstraint  - 鲁棒转移的约束
            %   [5] shrunkConstraint - 名义转移的约束
            
            arguments
                sysModel
                stateSpace
                modes
                biggerRegion
                smallerRegion
                options.maxIter = 1000
                options.verbose = true
                options.stateConstraint = []
                options.shrunkConstraint = []
                options.shrinkRatioConstraint = 1.0
            end
            
            obj.sysModel = sysModel;
            obj.stateSpace = stateSpace;
            obj.modes = modes;
            obj.biggerRegion = biggerRegion;
            obj.smallerRegion = smallerRegion;
            obj.stateConstraint = options.stateConstraint;
            obj.shrunkConstraint = options.shrunkConstraint;
            obj.shrinkRatioConstraint = options.shrinkRatioConstraint;
            
            % 如果没有提供shrunkConstraint，默认使用stateConstraint
            if isempty(obj.shrunkConstraint) && ~isempty(obj.stateConstraint)
                obj.shrunkConstraint = obj.stateConstraint;
            end
            
            % 计算区域内的状态索引
            obj.biggerStates = stateSpace.regionToStates(biggerRegion);
            obj.smallerStates = stateSpace.regionToStates(smallerRegion);
            
            % 预计算满足约束的状态
            [obj.constrainedStates, obj.shrunkConstrainedStates] = ...
                obj.computeConstrainedStates(options.verbose);
            
            % 执行K-不变集计算
            [obj.reachSetRobust, obj.reachSetNominal, obj.controllers, ...
             obj.iterations, obj.converged, obj.message] = ...
                obj.computeKInvariant(options.maxIter, options.verbose);
        end
        
        function [constrainedIdx, shrunkConstrainedIdx] = computeConstrainedStates(obj, verbose)
            % 预计算满足约束的状态索引
            %
            % 输出:
            %   constrainedIdx       - 满足约束集合的状态索引数组
            %   shrunkConstrainedIdx - 满足缩小约束集合的状态索引数组
            
            n_states = obj.stateSpace.n_states;
            
            % 无约束的情况
            if isempty(obj.stateConstraint)
                constrainedIdx = (1:n_states)';
                shrunkConstrainedIdx = (1:n_states)';
                return;
            end
            
            if verbose
                fprintf('正在计算满足约束的状态...');
            end
            
            isConstrained = false(n_states, 1);
            isShrunkConstrained = false(n_states, 1);
            
            hasShrunkConstraint = ~isempty(obj.shrunkConstraint);
            
            for q = 1:n_states
                x_c = obj.stateSpace.stateToCoord(q);
                
                % 检查约束集合
                if obj.stateConstraint(x_c)
                    isConstrained(q) = true;
                end
                
                % 检查缩小约束集合
                if hasShrunkConstraint && obj.shrunkConstraint(x_c)
                    isShrunkConstrained(q) = true;
                elseif ~hasShrunkConstraint && isConstrained(q)
                    isShrunkConstrained(q) = true;
                end
            end
            
            constrainedIdx = find(isConstrained);
            shrunkConstrainedIdx = find(isShrunkConstrained);
            
            if verbose
                fprintf(' 完成\n');
                fprintf('  - 约束集合: %d/%d 状态满足 (%.1f%%)\n', ...
                    length(constrainedIdx), n_states, 100*length(constrainedIdx)/n_states);
                fprintf('  - 缩小约束集合: %d/%d 状态满足 (%.1f%%)\n', ...
                    length(shrunkConstrainedIdx), n_states, 100*length(shrunkConstrainedIdx)/n_states);
            end
        end
        
        % function [reachRobust, reachNominal, ctrl, iter, success, msg] = ...
        %         computeKInvariant(obj, maxIter, verbose)
        %     % 计算K-不变集 (新版算法: 分离式集合扩展)
        %     %
        %     % 新算法:
        %     %   1. 计算 shrunkConstraint 中可以一步到达 smallerRegion 的状态 (名义可达)
        %     %   2. 计算 stateConstraint 中可以一步到达 biggerRegion 的状态 (鲁棒可达)
        %     %   3. 每一步都验证: 鲁棒可达集 >= 名义可达集
        %     %   4. 如果不满足，发出警告提醒重新设置参数
        %     %
        %     % 返回:
        %     %   reachRobust  - 鲁棒可达集值
        %     %   reachNominal - 名义可达集值
        %     %   ctrl         - 控制器映射
        %     %   iter         - 迭代步数
        %     %   success      - 是否收敛
        %     %   msg          - 状态消息
            
        %     n_states = obj.stateSpace.n_states;
        %     n_modes = size(obj.modes, 2);
            
        %     % 预计算所有状态的转移关系
        %     if verbose
        %         fprintf('正在构建转移模型 (共 %d 个状态, %d 个模式)...\n', n_states, n_modes);
        %     end
        %     [DeltaRobust, DeltaNominal] = obj.buildTransitionModel(n_states, n_modes, verbose);
            
        %     % 初始化可达集
        %     reachRobust = inf(n_states, 1);
        %     reachNominal = inf(n_states, 1);
        %     ctrl = zeros(n_states, 1);
            
        %     % 初始化: biggerRegion为0步鲁棒可达, smallerRegion为0步名义可达
        %     % 注意: 这些状态的控制器会在迭代中计算 (iter=1时会为它们找到控制器)
        %     reachRobust(obj.biggerStates) = 0;
        %     reachNominal(obj.smallerStates) = 0;
            
        %     % ===== 为初始目标区域计算控制器 =====
        %     % 目标区域内的状态也需要控制器来保持在区域内
        %     if verbose
        %         fprintf('为初始目标区域计算控制器...\n');
        %     end
        %     for i = 1:length(obj.smallerStates)
        %         q = obj.smallerStates(i);
        %         for p = 1:n_modes
        %             idx = (q-1)*n_modes + p;
        %             DelNominal = DeltaNominal(idx, :);
                    
        %             % 检查名义转移是否有效
        %             if ~all(DelNominal)
        %                 continue;
        %             end
                    
        %             % 获取名义后继状态集合
        %             Q_succ_nominal = obj.getSuccessorStates(DelNominal(1), DelNominal(2));
                    
        %             % 条件: 名义转移保持在目标区域内 (所有后继状态的reachNominal都是0)
        %             if all(reachNominal(Q_succ_nominal) == 0)
        %                 ctrl(q) = p;
        %                 break;  % 找到有效控制即可
        %             end
        %         end
        %     end
            
        %     % 统计目标区域控制器覆盖情况
        %     nCtrlInSmaller = sum(ctrl(obj.smallerStates) ~= 0);
        %     if verbose
        %         fprintf('初始目标区域控制器覆盖: %d/%d (%.1f%%)\n', ...
        %             nCtrlInSmaller, length(obj.smallerStates), ...
        %             100*nCtrlInSmaller/length(obj.smallerStates));
        %     end
            
        %     if verbose
        %         fprintf('初始化: biggerRegion %d状态(鲁棒0步), smallerRegion %d状态(名义0步)\n', ...
        %             length(obj.biggerStates), length(obj.smallerStates));
        %         fprintf('shrunkConstraint包含 %d 个状态, stateConstraint包含 %d 个状态\n', ...
        %             length(obj.shrunkConstrainedStates), length(obj.constrainedStates));
        %         fprintf('\n开始迭代计算K-不变集 (分离式集合扩展算法)...\n');
        %         fprintf('收敛条件: biggerRegion中所有%d个状态都在名义可达集中\n', length(obj.biggerStates));
        %         fprintf('约束条件: 每步鲁棒可达集 >= 名义可达集\n\n');
        %     end
            
        %     success = false;
        %     msg = '';
            
        %     for iter = 1:maxIter
        %         newNominalCount = 0;  % 本轮新增名义可达状态数
        %         newRobustCount = 0;   % 本轮新增鲁棒可达状态数
                
        %         % ===== 第一步: 扩展名义可达集 =====
        %         % 在 shrunkConstraint 中寻找可以一步到达当前名义可达集的状态
        %         for i = 1:length(obj.shrunkConstrainedStates)
        %             q = obj.shrunkConstrainedStates(i);
                    
        %             % 跳过已有控制器且在名义可达集中的状态
        %             if reachNominal(q) ~= inf && ctrl(q) ~= 0
        %                 continue;
        %             end
                    
        %             for p = 1:n_modes
        %                 idx = (q-1)*n_modes + p;
        %                 DelNominal = DeltaNominal(idx, :);
                        
        %                 % 检查名义转移是否有效
        %                 if ~all(DelNominal)
        %                     continue;
        %                 end
                        
        %                 % 获取名义后继状态集合
        %                 Q_succ_nominal = obj.getSuccessorStates(DelNominal(1), DelNominal(2));
                        
        %                 % 条件: 名义转移到达前(k-1)步名义可达集
        %                 if all(reachNominal(Q_succ_nominal) <= iter-1)
        %                     % 只有之前是inf时才更新reachNominal (保持目标区域的状态为0)
        %                     if reachNominal(q) == inf
        %                         reachNominal(q) = iter;
        %                         newNominalCount = newNominalCount + 1;
        %                     end
        %                     % 记录控制器
        %                     if ctrl(q) == 0
        %                         ctrl(q) = p;
        %                     end
        %                     break;  % 找到有效控制即可
        %                 end
        %             end
        %         end
                
        %         % ===== 第二步: 扩展鲁棒可达集 =====
        %         % 在 stateConstraint 中寻找可以一步到达当前鲁棒可达集的状态
        %         for i = 1:length(obj.constrainedStates)
        %             q = obj.constrainedStates(i);
                    
        %             % 跳过已在鲁棒可达集中的状态
        %             if reachRobust(q) ~= inf
        %                 continue;
        %             end
                    
        %             for p = 1:n_modes
        %                 idx = (q-1)*n_modes + p;
        %                 DelRobust = DeltaRobust(idx, :);
                        
        %                 % 检查鲁棒转移是否有效
        %                 if ~all(DelRobust)
        %                     continue;
        %                 end
                        
        %                 % 获取鲁棒后继状态集合
        %                 Q_succ_robust = obj.getSuccessorStates(DelRobust(1), DelRobust(2));
                        
        %                 % 条件: 鲁棒转移到达前(k-1)步鲁棒可达集
        %                 if all(reachRobust(Q_succ_robust) <= iter-1)
        %                     reachRobust(q) = iter;
        %                     newRobustCount = newRobustCount + 1;
        %                     break;  % 找到有效控制即可
        %                 end
        %             end
        %         end
                
        %         % ===== 第三步: 验证约束条件 =====
        %         % 检查鲁棒可达集是否 >= 名义可达集
        %         nominalReachableStates = find(reachNominal ~= inf);
        %         robustReachableStates = find(reachRobust ~= inf);
                
        %         % 名义可达的状态必须也是鲁棒可达的
        %         nominalNotInRobust = setdiff(nominalReachableStates, robustReachableStates);
                
        %         if ~isempty(nominalNotInRobust)
        %             msg = sprintf('警告: 迭代%d发现%d个名义可达但非鲁棒可达的状态！请调整集合参数', ...
        %                 iter, length(nominalNotInRobust));
        %             if verbose
        %                 fprintf('\n!!! %s !!!\n', msg);
        %                 fprintf('建议: 增大biggerRegion或减小smallerRegion，或调整constraint参数\n');
        %                 % 显示部分问题状态
        %                 nShow = min(5, length(nominalNotInRobust));
        %                 fprintf('问题状态示例 (显示前%d个):\n', nShow);
        %                 for j = 1:nShow
        %                     q = nominalNotInRobust(j);
        %                     x_c = obj.stateSpace.stateToCoord(q);
        %                     fprintf('  状态%d: [%.2f, %.2f, %.2f], 名义可达步数=%d\n', ...
        %                         q, x_c(1), x_c(2), x_c(3), reachNominal(q));
        %                 end
        %             end
        %             % 可以选择中断或继续
        %             % break;  % 如果需要严格模式，取消此注释
        %         end
                
        %         % 计算统计
        %         nNominalTotal = length(nominalReachableStates);
        %         nRobustTotal = length(robustReachableStates);
                
        %         % 计算覆盖率: biggerRegion中在名义可达集中的状态比例
        %         nNominalInBigger = sum(reachNominal(obj.biggerStates) ~= inf);
        %         nTotalBigger = length(obj.biggerStates);
        %         coveragePercent = 100 * nNominalInBigger / nTotalBigger;
                
        %         if verbose
        %             fprintf('迭代 %d: 名义新增 %d (总%d), 鲁棒新增 %d (总%d), biggerRegion覆盖率 %.1f%%\n', ...
        %                 iter, newNominalCount, nNominalTotal, newRobustCount, nRobustTotal, coveragePercent);
        %             if nRobustTotal < nNominalTotal
        %                 fprintf('  ⚠ 鲁棒可达(%d) < 名义可达(%d)\n', nRobustTotal, nNominalTotal);
        %             end
        %         end
                
        %         % 检查收敛条件: biggerRegion中所有状态都在名义可达集中
        %         if nNominalInBigger == nTotalBigger
        %             success = true;
        %             msg = sprintf('收敛成功！迭代%d步，biggerRegion 完全覆盖', iter);
        %             if verbose
        %                 fprintf('%s\n', msg);
        %             end
        %         end
                
        %         % 检查是否停滞 (本轮名义和鲁棒都没有新增状态)
        %         if newNominalCount == 0 && newRobustCount == 0
        %             if ~success
        %                 msg = sprintf('迭代%d停滞: 本轮未发现新状态, 覆盖率%.1f%% (%d/%d)', ...
        %                     iter, coveragePercent, nNominalInBigger, nTotalBigger);
        %                 if verbose
        %                     fprintf('\n警告: %s\n', msg);
        %                     fprintf('建议: 尝试调整shrinkRatioRegion或shrinkRatioConstraint参数\n');
        %                 end
        %             end
        %             break;
        %         end
        %     end
            
        %     if iter >= maxIter && ~success
        %         nNominalInBigger = sum(reachNominal(obj.biggerStates) ~= inf);
        %         nTotalBigger = length(obj.biggerStates);
        %         msg = sprintf('达到最大迭代次数%d, 覆盖率%.1f%% (%d/%d)', ...
        %             maxIter, 100*nNominalInBigger/nTotalBigger, nNominalInBigger, nTotalBigger);
        %         if verbose
        %             fprintf('\n警告: %s\n', msg);
        %         end
        %     end
            
        %     % ===== 边界状态扩展阶段 =====
        %     % 处理在stateConstraint但不在shrunkConstraint的状态
        %     % 这些状态只能通过robust transition到达已有的reachSetRobust
        %     [reachRobust, ctrl] = obj.expandBoundaryStates(...
        %         reachRobust, reachNominal, ctrl, DeltaRobust, n_modes, maxIter, verbose);
        % end
        
        % ===== 旧版算法 (联合可达方式) =====
        function [reachRobust, reachNominal, ctrl, iter, success, msg] = ...
                computeKInvariant(obj, maxIter, verbose)
            % 计算K-不变集 (旧版算法: 联合可达方式)
            %
            % 算法:
            %   对于shrunkConstraint中的状态q和控制p:
            %   - 名义转移: q在控制p下到达前(k-1)步名义可达集
            %   - 鲁棒转移: 同一个(q,p)到达前(k-1)步鲁棒可达集且满足stateConstraint
            %   - 同时满足两个条件则记录q为第k步可达
            %
            % 返回:
            %   reachRobust  - 鲁棒可达集值
            %   reachNominal - 名义可达集值
            %   ctrl         - 控制器映射
            %   iter         - 迭代步数
            %   success      - 是否收敛
            %   msg          - 状态消息
            
            n_states = obj.stateSpace.n_states;
            n_modes = size(obj.modes, 2);
            
            % 预计算所有状态的转移关系
            if verbose
                fprintf('正在构建转移模型 (共 %d 个状态, %d 个模式)...\n', n_states, n_modes);
            end
            [DeltaRobust, DeltaNominal] = obj.buildTransitionModel(n_states, n_modes, verbose);
            
            % 初始化可达集
            reachRobust = inf(n_states, 1);
            reachNominal = inf(n_states, 1);
            ctrl = zeros(n_states, 1);
            
            % 初始化: biggerRegion为0步鲁棒可达, smallerRegion为0步名义可达
            reachRobust(obj.biggerStates) = 0;
            reachNominal(obj.smallerStates) = 0;
            
            if verbose
                fprintf('初始化: biggerRegion %d状态(鲁棒0步), smallerRegion %d状态(名义0步)\n', ...
                    length(obj.biggerStates), length(obj.smallerStates));
                fprintf('shrunkConstraint包含 %d 个状态, stateConstraint包含 %d 个状态\n', ...
                    length(obj.shrunkConstrainedStates), length(obj.constrainedStates));
                fprintf('\n开始迭代计算K-不变集...\n');
                fprintf('收敛条件: biggerRegion中所有%d个状态都在名义可达集中\n\n', length(obj.biggerStates));
            end
            
            success = false;
            msg = '';
            
            for iter = 1:maxIter
                newJointCount = 0;  % 新增联合可达状态数
                
                % 遍历stateConstraint中的状态
                for i = 1:length(obj.constrainedStates)
                    q = obj.constrainedStates(i);
                    
                    % 跳过已经找到控制的状态（而不是跳过已在可达集中的状态）
                    if ctrl(q) ~= 0
                        continue;
                    end
                    
                    for p = 1:n_modes
                        idx = (q-1)*n_modes + p;
                        DelRobust = DeltaRobust(idx, :);
                        DelNominal = DeltaNominal(idx, :);
                        
                        % 检查转移是否有效 (同一个(q,p)必须两个转移都有效)
                        if ~all(DelRobust) || ~all(DelNominal)
                            continue;
                        end
                        
                        % 获取后继状态集合
                        Q_succ_robust = obj.getSuccessorStates(DelRobust(1), DelRobust(2));
                        Q_succ_nominal = obj.getSuccessorStates(DelNominal(1), DelNominal(2));
                        
                        % 条件1: 名义转移到达前(k-1)步名义可达集
                        nominalOK = all(reachNominal(Q_succ_nominal) <= iter-1);
                        
                        % 条件2: 鲁棒转移到达前(k-1)步鲁棒可达集
                        robustOK = all(reachRobust(Q_succ_robust) <= iter-1);
                        
                        % 同时满足两个条件
                        if nominalOK && robustOK
                            % 只有之前没有控制的状态才统计为新增
                            newJointCount = newJointCount + 1;
                            % 只在之前是inf时才更新可达步数，保持初始目标集的状态为0
                            if reachNominal(q) == inf
                                reachNominal(q) = iter;
                            end
                            if reachRobust(q) == inf
                                reachRobust(q) = iter;
                            end
                            ctrl(q) = p;
                            break;  % 找到有效控制即可
                        end
                    end
                end
                
                % 计算覆盖率: biggerRegion中有控制器的状态比例
                nWithCtrlInBigger = sum(ctrl(obj.biggerStates) ~= 0);
                nTotalBigger = length(obj.biggerStates);
                coveragePercent = 100 * nWithCtrlInBigger / nTotalBigger;
                
                % 检查收敛条件: biggerRegion中所有状态都有控制器
                if nWithCtrlInBigger == nTotalBigger
                    success = true;
                    msg = sprintf('收敛成功！迭代%d步，biggerRegion 完全覆盖', iter);
                    if verbose
                        fprintf('迭代 %d: 新增联合可达 %d, biggerRegion 覆盖率 %.1f%% (%d/%d)\n', ...
                            iter, newJointCount, coveragePercent, nWithCtrlInBigger, nTotalBigger);
                        fprintf('%s\n', msg);
                        fprintf('注意：biggerRegion 已完全覆盖，继续迭代以发现更多边界状态\n');
                    end
                    % 不 break，继续迭代处理边界状态
                end
                
                % 检查是否停滞 (本轮没有新增状态)
                if newJointCount == 0
                    msg = sprintf('迭代%d停滞: 本轮未发现新的联合可达状态, 覆盖率%.1f%% (%d/%d)', ...
                        iter, coveragePercent, nWithCtrlInBigger, nTotalBigger);
                    if verbose
                        fprintf('\n警告: %s\n', msg);
                        fprintf('建议: 尝试调整shrinkRatioRegion或shrinkRatioConstraint参数\n');
                    end
                    break;
                end
                
                if verbose
                    fprintf('迭代 %d: 新增联合可达 %d, biggerRegion覆盖率 %.1f%% (%d/%d)\n', ...
                        iter, newJointCount, coveragePercent, nWithCtrlInBigger, nTotalBigger);
                end
            end
            
            if iter >= maxIter && ~success
                nWithCtrlInBigger = sum(ctrl(obj.biggerStates) ~= 0);
                nTotalBigger = length(obj.biggerStates);
                msg = sprintf('达到最大迭代次数%d, 覆盖率%.1f%% (%d/%d)', ...
                    maxIter, 100*nWithCtrlInBigger/nTotalBigger, nWithCtrlInBigger, nTotalBigger);
                if verbose
                    fprintf('\n警告: %s\n', msg);
                end
            end
            
            % ===== 边界状态扩展阶段 =====
            % 处理在stateConstraint但不在shrunkConstraint的状态
            % 这些状态只能通过robust transition到达已有的reachSetRobust
            [reachRobust, ctrl] = obj.expandBoundaryStates(...
                reachRobust, reachNominal, ctrl, DeltaRobust, n_modes, maxIter, verbose);
        end
        
        function [reachRobust, ctrl] = expandBoundaryStates(obj, reachRobust, reachNominal, ctrl, DeltaRobust, n_modes, maxIter, verbose)
            % 边界状态扩展: 处理在stateConstraint但不在shrunkConstraint的状态
            %
            % 算法:
            %   对于边界状态q (在stateConstraint但不在shrunkConstraint):
            %   - 使用robust transition检查一步能到达的box
            %   - 如果box内所有状态的reachSetRobust都不是inf
            %   - 且 max(box内值) + 1 <= max(reachSetNominal)
            %   - 则更新该状态的reachSetRobust和controllers
            %
            % 输入:
            %   reachRobust  - 鲁棒可达集值
            %   reachNominal - 名义可达集值
            %   ctrl         - 控制器映射
            %   DeltaRobust  - 鲁棒转移表
            %   n_modes      - 控制模式数
            %   maxIter      - 最大迭代次数
            %   verbose      - 是否显示进度
            %
            % 输出:
            %   reachRobust  - 更新后的鲁棒可达集值
            %   ctrl         - 更新后的控制器映射
            
            % 计算边界状态: 在stateConstraint但不在shrunkConstraint
            boundaryStates = setdiff(obj.constrainedStates, obj.shrunkConstrainedStates);
            
            if isempty(boundaryStates)
                if verbose
                    fprintf('\n无边界状态需要扩展\n');
                end
                return;
            end
            
            % 计算reachSetNominal的最大有限值
            finiteNominal = reachNominal(reachNominal ~= inf);
            if isempty(finiteNominal)
                if verbose
                    fprintf('\n警告: reachSetNominal中没有有限值，跳过边界状态扩展\n');
                end
                return;
            end
            maxNominalReach = max(finiteNominal);
            
            if verbose
                fprintf('\n===== 边界状态扩展阶段 =====\n');
                fprintf('边界状态数: %d (在stateConstraint但不在shrunkConstraint)\n', length(boundaryStates));
                fprintf('reachSetNominal最大值: %d\n', maxNominalReach);
            end
            
            totalBoundaryAdded = 0;
            
            for boundaryIter = 1:maxIter
                newBoundaryCount = 0;
                
                for i = 1:length(boundaryStates)
                    q = boundaryStates(i);
                    
                    % 跳过已有控制的状态
                    if ctrl(q) ~= 0
                        continue;
                    end
                    
                    for p = 1:n_modes
                        idx = (q-1)*n_modes + p;
                        DelRobust = DeltaRobust(idx, :);
                        
                        % 检查鲁棒转移是否有效
                        if ~all(DelRobust)
                            continue;
                        end
                        
                        % 获取后继状态集合
                        Q_succ_robust = obj.getSuccessorStates(DelRobust(1), DelRobust(2));
                        
                        % 检查box内所有状态的reachSetRobust是否都不是inf
                        robustValues = reachRobust(Q_succ_robust);
                        if any(robustValues == inf)
                            continue;
                        end
                        
                        % 计算该状态的reachSetRobust值
                        candidateReach = max(robustValues) + 1;
                        
                        % 检查是否超过maxNominalReach
                        if candidateReach > maxNominalReach
                            continue;
                        end
                        
                        % 通过所有检查，添加该状态
                        reachRobust(q) = candidateReach;
                        ctrl(q) = p;
                        newBoundaryCount = newBoundaryCount + 1;
                        break;  % 找到有效控制即可
                    end
                end
                
                totalBoundaryAdded = totalBoundaryAdded + newBoundaryCount;
                
                if verbose
                    fprintf('边界扩展迭代 %d: 新增 %d 个边界状态\n', boundaryIter, newBoundaryCount);
                end
                
                % 收敛条件: 本轮没有新增状态
                if newBoundaryCount == 0
                    if verbose
                        fprintf('边界状态扩展完成，共添加 %d 个边界状态\n', totalBoundaryAdded);
                    end
                    break;
                end
            end
            
            if verbose
                fprintf('========================\n');
            end
        end
        
        function [DeltaRobust, DeltaNominal] = buildTransitionModel(obj, n_states, n_modes, verbose)
            % 构建状态转移模型
            %
            % 转移约束:
            %   - 鲁棒转移: 后继状态必须满足stateConstraint
            %   - 名义转移: 后继状态必须满足shrunkConstraint
            %
            % 注意: 边界状态(在stateConstraint但不在shrunkConstraint)只计算鲁棒转移
            %
            % 返回:
            %   DeltaRobust  - 鲁棒转移表 [n_states*n_modes x 2]
            %   DeltaNominal - 名义转移表 [n_states*n_modes x 2]
            
            if nargin < 4
                verbose = false;
            end
            
            DeltaRobust = zeros(n_states * n_modes, 2);
            DeltaNominal = zeros(n_states * n_modes, 2);
            
            ss = obj.stateSpace;
            model = obj.sysModel;
            d_x = ss.d_x;
            hasStateConstraint = ~isempty(obj.stateConstraint);
            hasShrunkConstraint = ~isempty(obj.shrunkConstraint);
            
            % 需要处理的状态: 所有stateConstraint中的状态都计算两种转移
            % shrunkConstraint与stateConstraint相同，无边界状态
            boundaryStates = [];
            
            % 所有constrained状态都计算两种转移
            shrunkStates = obj.constrainedStates;
            nShrunk = length(shrunkStates);
            nBoundary = length(boundaryStates);
            
            if verbose
                fprintf('  shrunkConstraint状态: %d, 边界状态: %d\n', nShrunk, nBoundary);
            end
            
            % 进度显示间隔
            totalToProcess = nShrunk + nBoundary;
            progressInterval = max(1, floor(totalToProcess / 20));
            
            % 第一部分: 处理shrunkConstraint中的状态 (计算两种转移)
            for i = 1:nShrunk
                q = shrunkStates(i);
                
                % 显示进度
                if verbose && (mod(i, progressInterval) == 0)
                    fprintf('  构建进度: %d/%d (%.1f%%)\n', i, totalToProcess, 100*i/totalToProcess);
                end
                
                x_c = ss.stateToCoord(q);
                
                for p = 1:n_modes
                    u = obj.modes(:, p);
                    idx = (q-1)*n_modes + p;
                    
                    % 计算鲁棒可达集 (考虑扰动)
                    [x_min_r, x_max_r] = model.reachSetWithDisturbance(x_c, u, d_x);
                    x_min_r = ss.correctAngle(x_min_r);
                    x_max_r = ss.correctAngle(x_max_r);
                    
                    if ss.isInBound([x_min_r, x_max_r])
                        min_succ = ss.coordToState(x_min_r, 0);
                        max_succ = ss.coordToState(x_max_r, 1);
                        
                        % 检查所有后继状态是否满足stateConstraint
                        robustValid = true;
                        if hasStateConstraint
                            Q_succ = obj.getSuccessorStates(min_succ, max_succ);
                            for j = 1:length(Q_succ)
                                x_succ = ss.stateToCoord(Q_succ(j));
                                if ~obj.stateConstraint(x_succ)
                                    robustValid = false;
                                    break;
                                end
                            end
                        end
                        
                        if robustValid
                            DeltaRobust(idx, :) = [min_succ, max_succ];
                        end
                    end
                    
                    % 计算名义可达集 (不考虑扰动)
                    [x_min_n, x_max_n] = model.reachSetNominal(x_c, u, d_x);
                    x_min_n = ss.correctAngle(x_min_n);
                    x_max_n = ss.correctAngle(x_max_n);
                    
                    if ss.isInBound([x_min_n, x_max_n])
                        min_succ = ss.coordToState(x_min_n, 0);
                        max_succ = ss.coordToState(x_max_n, 1);
                        
                        % 检查所有后继状态是否满足stateConstraint（名义与鲁棒使用相同约束）
                        nominalValid = true;
                        if hasStateConstraint
                            Q_succ = obj.getSuccessorStates(min_succ, max_succ);
                            for j = 1:length(Q_succ)
                                x_succ = ss.stateToCoord(Q_succ(j));
                                if ~obj.stateConstraint(x_succ)
                                    nominalValid = false;
                                    break;
                                end
                            end
                        end
                        
                        if nominalValid
                            DeltaNominal(idx, :) = [min_succ, max_succ];
                        end
                    end
                end
            end
            
            % 第二部分: 处理边界状态 (只计算鲁棒转移)
            for i = 1:nBoundary
                q = boundaryStates(i);
                
                % 显示进度
                progressIdx = nShrunk + i;
                if verbose && (mod(progressIdx, progressInterval) == 0 || i == nBoundary)
                    fprintf('  构建进度: %d/%d (%.1f%%)\n', progressIdx, totalToProcess, 100*progressIdx/totalToProcess);
                end
                
                x_c = ss.stateToCoord(q);
                
                for p = 1:n_modes
                    u = obj.modes(:, p);
                    idx = (q-1)*n_modes + p;
                    
                    % 只计算鲁棒可达集 (考虑扰动)
                    [x_min_r, x_max_r] = model.reachSetWithDisturbance(x_c, u, d_x);
                    x_min_r = ss.correctAngle(x_min_r);
                    x_max_r = ss.correctAngle(x_max_r);
                    
                    if ss.isInBound([x_min_r, x_max_r])
                        min_succ = ss.coordToState(x_min_r, 0);
                        max_succ = ss.coordToState(x_max_r, 1);
                        
                        % 检查所有后继状态是否满足stateConstraint
                        robustValid = true;
                        if hasStateConstraint
                            Q_succ = obj.getSuccessorStates(min_succ, max_succ);
                            for j = 1:length(Q_succ)
                                x_succ = ss.stateToCoord(Q_succ(j));
                                if ~obj.stateConstraint(x_succ)
                                    robustValid = false;
                                    break;
                                end
                            end
                        end
                        
                        if robustValid
                            DeltaRobust(idx, :) = [min_succ, max_succ];
                        end
                    end
                    % 边界状态不计算名义转移
                end
            end
        end
        
        function Q_succ = getSuccessorStates(obj, minState, maxState)
            % 获取状态范围内的所有后继状态
            %
            % 输入:
            %   minState - 最小状态索引
            %   maxState - 最大状态索引
            % 输出:
            %   Q_succ - 后继状态集合
            
            ss = obj.stateSpace;
            Imin = ss.stateToIndex(minState);
            Imax = ss.stateToIndex(maxState);
            
            % 处理角度环绕情况
            if Imin(ss.n_dim) <= Imax(ss.n_dim)
                Q_succ = ss.indexBoxToStates(Imin, Imax)';
            else
                % 角度跨越边界，需要分成两部分
                Imin_wrap = Imin; Imin_wrap(ss.n_dim) = 1;
                Imax_wrap = Imax; Imax_wrap(ss.n_dim) = ss.n_x(ss.n_dim);
                Q_succ = ss.indexBoxToStates(Imin_wrap, Imax_wrap)';
            end
        end
        
        function u = getControl(obj, x)
            % 获取给定状态的控制输入
            %
            % 输入:
            %   x - 连续状态
            % 输出:
            %   u - 控制输入，如果状态没有控制器返回空
            
            q = obj.stateSpace.coordToState(x, 0);
            modeIdx = obj.controllers(q);
            
            if modeIdx == 0
                u = [];
                warning('状态 [%.2f, %.2f, %.2f] 没有控制器', x(1), x(2), x(3));
            else
                u = obj.modes(:, modeIdx);
            end
        end
        
        function stepsToTarget = getStepsToTarget(obj, x, useRobust)
            % 获取从给定状态到目标的步数
            %
            % 输入:
            %   x         - 连续状态
            %   useRobust - 是否使用鲁棒可达集 (默认 false, 使用名义可达集)
            % 输出:
            %   stepsToTarget - 到目标的步数，inf表示不可达
            
            if nargin < 3
                useRobust = false;
            end
            
            q = obj.stateSpace.coordToState(x, 0);
            
            if useRobust
                stepsToTarget = obj.reachSetRobust(q);
            else
                stepsToTarget = obj.reachSetNominal(q);
            end
        end
        
        function trajectory = simulate(obj, x0, maxSteps, useDisturbance, distFunc, continueAfterReach)
            % 从初始状态模拟轨迹
            %
            % 输入:
            %   x0             - 初始状态
            %   maxSteps       - 最大步数 (默认 100)
            %   useDisturbance - 是否添加扰动 (默认 false)
            %   distFunc       - 扰动生成函数 (默认均匀随机)
            %   continueAfterReach - 到达目标后是否继续仿真 (默认 false)
            % 输出:
            %   trajectory - 结构体包含:
            %       .x - 状态轨迹 [n_dim x nSteps]
            %       .u - 控制轨迹 [n_u x nSteps-1]
            %       .success - 是否到达目标
                            
            arguments
                obj
                x0
                maxSteps = 100
                useDisturbance = false
                distFunc = []
                continueAfterReach = false
            end
                            
            if isempty(distFunc)
                % 默认：边界上的均匀随机扰动
                distFunc = @() obj.sysModel.bound_w(:,1) + ...
                    (obj.sysModel.bound_w(:,2) - obj.sysModel.bound_w(:,1)) .* rand(obj.sysModel.n_w, 1);
            end
                            
            trajectory.x = x0;
            trajectory.u = [];
            trajectory.success = false;
                            
            x = x0;
            reachedTarget = false;
                            
            for step = 1:maxSteps
                % 获取控制
                u = obj.getControl(x);
                if isempty(u)
                    warning('轨迹在步骤 %d 中断：状态不可达', step);
                    break;
                end
                                
                % 先执行状态转移
                if useDisturbance
                    w = distFunc();
                    x_next = obj.sysModel.stepWithDisturbance(x, u, w);
                else
                    x_next = obj.sysModel.stepNominal(x, u);
                end
                                
                x_next = obj.stateSpace.correctAngle(x_next);
                                
                trajectory.x = [trajectory.x, x_next];
                trajectory.u = [trajectory.u, u];
                                
                x = x_next;
                        
                % 状态转移后检查是否到达目标
                if ~reachedTarget && obj.getStepsToTarget(x) == 0
                    trajectory.success = true;
                    reachedTarget = true;
                                    
                    % 如果不需要继续仿真，退出
                    if ~continueAfterReach
                        break;
                    end
                end
            end
        end
                
        function trajectory = simulateWithInput(obj, x0, u_seq, maxSteps, useDisturbance, distFunc, continueAfterReach)
            % 使用给定的控制输入序列模拟轨迹
            %
            % 输入:
            %   x0             - 初始状态
            %   u_seq          - 控制输入序列 [n_u x N]
            %   maxSteps       - 最大步数 (默认 length(u_seq))
            %   useDisturbance - 是否添加扰动 (默认 false)
            %   distFunc       - 扰动生成函数 (默认均匀随机)
            %   continueAfterReach - 到达目标后是否继续仿真 (默认 false)
            % 输出:
            %   trajectory - 结构体包含:
            %       .x - 状态轨迹 [n_dim x nSteps]
            %       .u - 控制轨迹 [n_u x nSteps-1]
            %       .success - 是否到达目标
                            
            arguments
                obj
                x0
                u_seq
                maxSteps = size(u_seq, 2)
                useDisturbance = false
                distFunc = []
                continueAfterReach = false
            end
                            
            if nargin < 5 || isempty(distFunc)
                % 默认：边界上的均匀随机扰动
                distFunc = @() obj.sysModel.bound_w(:,1) + ...
                    (obj.sysModel.bound_w(:,2) - obj.sysModel.bound_w(:,1)) .* rand(obj.sysModel.n_w, 1);
            end
                            
            trajectory.x = x0;
            trajectory.u = [];
            trajectory.success = false;
                            
            x = x0;
            reachedTarget = false;
            nSteps = min(maxSteps, size(u_seq, 2));
                            
            for step = 1:nSteps
                % 使用给定的控制输入
                u = u_seq(:, step);
                                
                % 执行状态转移
                if useDisturbance
                    w = distFunc();
                    x_next = obj.sysModel.stepWithDisturbance(x, u, w);
                else
                    x_next = obj.sysModel.stepNominal(x, u);
                end
                                
                x_next = obj.stateSpace.correctAngle(x_next);
                                
                trajectory.x = [trajectory.x, x_next];
                trajectory.u = [trajectory.u, u];
                                
                x = x_next;
                        
                % 状态转移后检查是否到达目标
                if ~reachedTarget && obj.getStepsToTarget(x) == 0
                    trajectory.success = true;
                    reachedTarget = true;
                                    
                    % 如果不需要继续仿真，退出
                    if ~continueAfterReach
                        break;
                    end
                end
            end
        end
        
        function stats = getStatistics(obj)
            % 获取K-不变集的统计信息
            %
            % 输出:
            %   stats - 结构体包含统计信息
            
            % 基本信息
            stats.totalStates = obj.stateSpace.n_states;
            
            % ===== 五个集合统计 =====
            % [1] Bounding Set
            stats.boundingSet = obj.stateSpace.bound;
            
            % [2] biggerRegion (鲁棒转移的初始目标)
            stats.biggerRegion = obj.biggerRegion;
            stats.biggerStatesCount = length(obj.biggerStates);
            
            % [3] smallerRegion (名义转移的初始目标)
            stats.smallerRegion = obj.smallerRegion;
            stats.smallerStatesCount = length(obj.smallerStates);
            
            % [4] stateConstraint (鲁棒转移的约束)
            stats.hasStateConstraint = ~isempty(obj.stateConstraint);
            stats.constrainedStatesCount = length(obj.constrainedStates);
            stats.constrainedRatio = 100 * length(obj.constrainedStates) / obj.stateSpace.n_states;
            
            % [5] shrunkConstraint (名义转移的约束)
            stats.hasShrunkConstraint = ~isempty(obj.shrunkConstraint);
            stats.shrunkConstrainedStatesCount = length(obj.shrunkConstrainedStates);
            stats.shrunkConstrainedRatio = 100 * length(obj.shrunkConstrainedStates) / obj.stateSpace.n_states;
            
            % 可达性统计
            stats.reachableRobustCount = sum(obj.reachSetRobust ~= inf);
            stats.reachableNominalCount = sum(obj.reachSetNominal ~= inf);
            stats.jointReachableCount = sum(obj.controllers ~= 0);  % 联合可达(有控制器)
            stats.biggerCoverageRobust = sum(obj.reachSetRobust(obj.biggerStates) ~= inf) / ...
                                         length(obj.biggerStates) * 100;
            stats.biggerCoverageNominal = sum(obj.reachSetNominal(obj.biggerStates) ~= inf) / ...
                                          length(obj.biggerStates) * 100;
            stats.biggerCoverageJoint = sum(obj.controllers(obj.biggerStates) ~= 0) / ...
                                        length(obj.biggerStates) * 100;
            
            % 迭代信息
            stats.iterations = obj.iterations;
            stats.converged = obj.converged;
        end
        
        function sets = getSets(obj)
            % 获取五个集合的详细信息
            %
            % 输出:
            %   sets - 结构体包含五个集合的信息
            %     .boundingSet       - [1] 离散化总区域
            %     .biggerRegion      - [2] 鲁棒转移的初始目标
            %     .smallerRegion     - [3] 名义转移的初始目标
            %     .stateConstraint   - [4] 鲁棒转移的约束函数
            %     .shrunkConstraint  - [5] 名义转移的约束函数
            %     及其对应的状态索引
            
            % [1] Bounding Set - 离散化总区域
            sets.boundingSet = obj.stateSpace.bound;
            
            % [2] biggerRegion (鲁棒转移的初始目标)
            sets.biggerRegion = obj.biggerRegion;
            sets.biggerStates = obj.biggerStates;
            
            % [3] smallerRegion (名义转移的初始目标)
            sets.smallerRegion = obj.smallerRegion;
            sets.smallerStates = obj.smallerStates;
            
            % [4] stateConstraint (鲁棒转移的约束)
            sets.stateConstraint = obj.stateConstraint;
            sets.constrainedStates = obj.constrainedStates;
            
            % [5] shrunkConstraint (名义转移的约束)
            sets.shrunkConstraint = obj.shrunkConstraint;
            sets.shrunkConstrainedStates = obj.shrunkConstrainedStates;
            
            % 缩放比例
            sets.shrinkRatioConstraint = obj.shrinkRatioConstraint;
        end
        
        function printSetsInfo(obj)
            % 打印五个集合的摘要信息
                    
            n_states = obj.stateSpace.n_states;
            bound = obj.stateSpace.bound;
                    
            fprintf('\n===== 五个集合信息 =====\n');
                    
            % [1] Bounding Set
            fprintf('[1] Bounding Set (离散化总区域):\n');
            fprintf('    x1 \u2208 [%.2f, %.2f]\n', bound(1,1), bound(1,2));
            fprintf('    x2 \u2208 [%.2f, %.2f]\n', bound(2,1), bound(2,2));
            fprintf('    theta \u2208 [%.2f, %.2f]\n', bound(3,1), bound(3,2));
            fprintf('    总状态数: %d\n', n_states);
                    
            % [2] biggerRegion
            fprintf('[2] biggerRegion (鲁棒转移的初始目标, 较大):\n');
            fprintf('    x1 \u2208 [%.2f, %.2f]\n', obj.biggerRegion(1,1), obj.biggerRegion(1,2));
            fprintf('    x2 \u2208 [%.2f, %.2f]\n', obj.biggerRegion(2,1), obj.biggerRegion(2,2));
            fprintf('    theta \u2208 [%.2f, %.2f]\n', obj.biggerRegion(3,1), obj.biggerRegion(3,2));
            fprintf('    状态数: %d (%.1f%%)\n', length(obj.biggerStates), 100*length(obj.biggerStates)/n_states);
                    
            % [3] smallerRegion
            fprintf('[3] smallerRegion (名义转移的初始目标, 较小):\n');
            fprintf('    x1 \u2208 [%.2f, %.2f]\n', obj.smallerRegion(1,1), obj.smallerRegion(1,2));
            fprintf('    x2 \u2208 [%.2f, %.2f]\n', obj.smallerRegion(2,1), obj.smallerRegion(2,2));
            fprintf('    theta \u2208 [%.2f, %.2f]\n', obj.smallerRegion(3,1), obj.smallerRegion(3,2));
            fprintf('    状态数: %d (%.1f%%)\n', length(obj.smallerStates), 100*length(obj.smallerStates)/n_states);
                    
            % [4] stateConstraint
            fprintf('[4] stateConstraint (鲁棒转移的约束):\n');
            if isempty(obj.stateConstraint)
                fprintf('    无约束\n');
            else
                fprintf('    满足约束的状态数: %d (%.1f%%)\n', ...
                    length(obj.constrainedStates), 100*length(obj.constrainedStates)/n_states);
            end
                    
            % [5] shrunkConstraint
            fprintf('[5] shrunkConstraint (名义转移的约束, 更严格):\n');
            if isempty(obj.shrunkConstraint)
                fprintf('    无约束\n');
            else
                fprintf('    满足约束的状态数: %d (%.1f%%)\n', ...
                    length(obj.shrunkConstrainedStates), 100*length(obj.shrunkConstrainedStates)/n_states);
            end
                    
            fprintf('========================\n');
        end
        
        function save(obj, filepath)
            % 将KInvariant对象保存到文件
            %
            % 用法:
            %   kinv.save('results/kinv_unicycle.mat')
            %
            % 输入:
            %   filepath - 保存路径，建议使用 .mat 扩展名
            
            % 确保目标目录存在
            [dirPath, ~, ~] = fileparts(filepath);
            if ~isempty(dirPath) && ~exist(dirPath, 'dir')
                mkdir(dirPath);
            end
            
            kinv = obj; %#ok<NASGU>
            save(filepath, 'kinv', '-v7.3');
            fprintf('K-Invariant 已保存至: %s\n', filepath);
        end
    end
    
    methods (Static)
        function obj = load(filepath)
            % 从文件加载KInvariant对象
            %
            % 用法:
            %   kinv = symctrl.KInvariant.load('results/kinv_unicycle.mat')
            %
            % 输入:
            %   filepath - 文件路径
            % 输出:
            %   obj - 加载的KInvariant对象
            
            if ~exist(filepath, 'file')
                error('文件不存在: %s', filepath);
            end
            
            data = load(filepath, 'kinv');
            obj = data.kinv;
            fprintf('K-Invariant 已从文件加载: %s\n', filepath);
        end
    end
end
