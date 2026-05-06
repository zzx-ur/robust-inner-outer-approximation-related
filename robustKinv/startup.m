%% Symbolic Control Toolbox - 初始化脚本
% 该脚本设置 symctrl 包的路径
%
% 使用方法:
%   1. 在 MATLAB 中 cd 到此目录
%   2. 运行 startup
%   3. 即可使用 symctrl 包中的所有功能
%
% 主要组件:
%   - symctrl.SystemModel    : 系统动力学定义
%   - symctrl.StateSpace     : 状态空间离散化
%   - symctrl.KInvariant     : K-不变集计算
%   - nominalcontractivity.* : 标称收缩 K-不变集计算
%   - symctrl.utils.*        : 工具函数
%   - symctrl.visualization.*: 可视化函数

% 获取当前文件夹路径
currentFolder = fileparts(mfilename('fullpath'));
if isempty(currentFolder)
    currentFolder = pwd;
end

% 添加主目录到路径 (包含 +symctrl 和 +nominalcontractivity 包)
addpath(currentFolder);

% 添加示例目录
addpath(fullfile(currentFolder, 'examples'));

% 显示欢迎信息
fprintf('\n');
fprintf('=============================================\n');
fprintf('  Symbolic Control Toolbox (symctrl)\n');
fprintf('  K-Invariant Set Computation\n');
fprintf('=============================================\n');
fprintf('\n');
fprintf('主要类:\n');
fprintf('  symctrl.SystemModel  - 系统动力学模型\n');
fprintf('  symctrl.StateSpace   - 状态空间离散化\n');
fprintf('  symctrl.KInvariant   - K-不变集计算\n');
fprintf('  nominalcontractivity.SystemModel - 标称系统模型\n');
fprintf('  nominalcontractivity.KInvariant  - 标称收缩 K-不变集计算\n');
fprintf('\n');
fprintf('运行示例: examples/example_unicycle_kinv.m\n');
fprintf('标称示例: examples/example_unicycle_nominal_contractivity.m\n');
fprintf('鲁棒可视化: examples/plot_robust_kinv.m\n');
fprintf('当前可视化: examples/plot_kinv.m\n');
fprintf('\n');
