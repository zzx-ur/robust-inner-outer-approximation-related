% % 1. 定义要添加的路径
% myPath = '/Users/zzx/Library/CloudStorage/GoogleDrive-zhixinzhao03@gmail.com/其他计算机/我的 MacBook Pro/thesis/tbxmanager';
% 
% % 2. 在默认用户目录打开/创建 startup.m
% fileID = fopen(fullfile(userpath, 'startup.m'), 'a');
% 
% % 3. 写入 addpath 指令 (自动处理转义)
% fprintf(fileID, '\naddpath(''%s'');\n', myPath);
% 
% % 4. 关闭文件并提示
% fclose(fileID);
% disp(['成功！已将路径写入: ' fullfile(userpath, 'startup.m')]);
% 
% %%
% clc; disp('--- 开始检查 MPT3 安装状态 ---');
% 
% % 1. 定义并添加基础路径
% basePath = '/Users/zzx/Library/CloudStorage/GoogleDrive-zhixinzhao03@gmail.com/其他计算机/我的 MacBook Pro/thesis/tbxmanager';
% 
% if exist(basePath, 'dir')
%     addpath(basePath);
%     fprintf('[OK] 已添加 tbxmanager 路径。\n');
% else
%     error('[Error] 找不到路径，请检查网盘是否挂载：\n%s', basePath);
% end

% 2. 加载子工具箱
try
    tbxmanager restorepath
    fprintf('[OK] tbxmanager restorepath 执行成功。\n');
catch
    warning('[Fail] tbxmanager restorepath 失败。请确保 tbxmanager 已安装。');
end

% % 3. 验证 MPT3

% if isempty(which('mpt_init'))
%     fprintf('[Error] 未找到 MPT3。正在尝试自动安装...\n');
%     % 尝试自动安装 MPT
%     tbxmanager install mpt mptdoc
% else
%     fprintf('[OK] 找到 MPT3。\n');
%     try
%         mpt_init; % 初始化
%         % 简单测试：创建一个多面体
%         P = Polyhedron('lb', -1, 'ub', 1);
%         fprintf('[Success] 测试通过！成功创建 Polyhedron 对象。\n');
%     catch ME
%         warning('[Error] MPT3 初始化或运行出错：%s', ME.message);
%     end
% end


%%



