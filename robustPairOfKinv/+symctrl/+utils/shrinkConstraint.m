function shrunkConstraint = shrinkConstraint(constraintFunc, shrinkRatio)
    % shrinkConstraint - 根据比例缩小约束集合
    %
    % 该函数通过缩小约束边界来创建更严格的约束。
    % 对于形如 f(x) <= b 的约束，缩小后变为 f(x) <= b * shrinkRatio^2
    % （使用平方是因为约束通常涉及二次形式）
    %
    % 输入:
    %   constraintFunc - 原始约束函数 @(x) -> logical
    %   shrinkRatio    - 缩小比例 (0, 1]，1表示不缩小
    %
    % 输出:
    %   shrunkConstraint - 缩小后的约束函数 @(x) -> logical
    %
    % 注意:
    %   此函数需要与具体的约束形式配合使用。
    %   对于复杂约束，建议用户自定义缩小后的约束函数。
    %
    % 示例:
    %   % 原始约束: x1^2 - x2^2 <= 4 且 4*x2^2 - x1^2 <= 16
    %   originalConstraint = @(x) (x(1)^2 - x(2)^2 <= 4) && (4*x(2)^2 - x(1)^2 <= 16);
    %   
    %   % 缩小约束（比例 0.8）
    %   shrunkConstraint = symctrl.utils.shrinkConstraint(originalConstraint, 0.8);
    
    arguments
        constraintFunc function_handle
        shrinkRatio (1,1) double {mustBePositive, mustBeLessThanOrEqual(shrinkRatio, 1)} = 1
    end
    
    if shrinkRatio >= 1
        % 不缩小，直接返回原约束
        shrunkConstraint = constraintFunc;
        return;
    end
    
    % 对于一般情况，我们通过"坐标缩放"来实现约束缩小
    % 如果原约束是 C(x)，缩小后的约束是 C(x / shrinkRatio)
    % 这相当于将状态空间缩小，使得约束更严格
    shrunkConstraint = @(x) constraintFunc(x / shrinkRatio);
end
