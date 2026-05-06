function shrunkRegion = shrinkRegion(region, shrinkRatio, shrinkDims)
    % shrinkRegion - 根据比例缩小区域
    %
    % 输入:
    %   region      - 原始区域 [n_dim x 2]，每行是 [min, max]
    %   shrinkRatio - 缩小比例 (0, 1]，1表示不缩小，0.5表示缩小到50%
    %   shrinkDims  - 需要缩小的维度索引 (可选，默认所有非角度维度)
    %                 例如 [1, 2] 表示只缩小前两个维度
    %
    % 输出:
    %   shrunkRegion - 缩小后的区域 [n_dim x 2]
    %
    % 示例:
    %   % 原始区域
    %   targetRegion = [[-1; -1; -pi], [1; 1; pi]];
    %   
    %   % 以0.6的比例缩小前两个维度（不缩小角度）
    %   shrunkRegion = symctrl.utils.shrinkRegion(targetRegion, 0.6, [1, 2]);
    %   % 结果: [[-0.6; -0.6; -pi], [0.6; 0.6; pi]]
    
    arguments
        region (:, 2) double
        shrinkRatio (1,1) double {mustBePositive, mustBeLessThanOrEqual(shrinkRatio, 1)} = 1
        shrinkDims (1,:) double = []
    end
    
    n_dim = size(region, 1);
    
    % 默认缩小所有维度（除了最后一个角度维度）
    if isempty(shrinkDims)
        shrinkDims = 1:(n_dim - 1);  % 默认不缩小最后一个维度（通常是角度）
    end
    
    shrunkRegion = region;
    
    for d = shrinkDims
        if d < 1 || d > n_dim
            continue;
        end
        
        % 计算中心点和半宽度
        center = (region(d, 1) + region(d, 2)) / 2;
        halfWidth = (region(d, 2) - region(d, 1)) / 2;
        
        % 按比例缩小
        newHalfWidth = halfWidth * shrinkRatio;
        
        shrunkRegion(d, 1) = center - newHalfWidth;
        shrunkRegion(d, 2) = center + newHalfWidth;
    end
end
