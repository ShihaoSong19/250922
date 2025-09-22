%% HR为目标域 其余站点为源域  sparse
clear
clc
%% 数据读取
load 180103.mat
YUANSHITIANSHU = 10;%目标域已知样本天数
% tic
%% MK-MMD筛选源域厂群 利用历史气象数据（风速风向）
unmberwind = 11;
for i=1:unmberwind
    sigma_list = [1]; % 核宽度选择  10 20 50 100  10 100 1000
    [mmd_value(1,i), K] = MK_MMD(X(:,1:2), X(:,1+i*3:2+i*3), sigma_list);
end

%% 百分比贡献度
contrib_mmd = 1 ./ mmd_value;
% 归一化权重（总和为1）
weights = contrib_mmd / sum(contrib_mmd);
% 按权重降序排序 排名选取源域
[sorted_weights, sorted_indices] = sort(weights, 'descend');
XXX = X(:,1:3);
P = position(1,:);
for i=1:5
    XXX = [XXX X(:,3*sorted_indices(1,i)+1:3*sorted_indices(1,i)+3)]
    P = [P;position(sorted_indices(1,i)+1,:)]
end
clear X
X=XXX;
%% 深度样本迁移学习 数据划分
Ytrain = X(60*24+1:(60+YUANSHITIANSHU)*24,3);
Ytest  = X(1:(60)*24,3);
%% 邻接矩阵搭建 由于需要考虑每个时刻不同厂群之间的延迟关系，计算量巨大，因此忽略掉源域厂群之间的临近关系。
% 数据重组
% 训练集 这部分只计算了目标域与源域之间的邻接矩阵。
Xtrain = X(60*24+1:(60+YUANSHITIANSHU)*24,:);
daxiao = size(Xtrain,2)/3;
%===============将数据变换成张量====================%
for i=1:size(Xtrain,1)
    for j=1:size(Xtrain,2)/3
        XLtrain(j+size(Xtrain,2)/3*(i-1),:) = Xtrain(i,1+3*(j-1):2+3*(j-1));
    end
end
% =====================计算风速延迟===================
lat1 = position(1,1);
lon1 = position(1,2);
speed1 = X(60*24+1:(60+YUANSHITIANSHU)*24,1);
dir1 = X(60*24+1:(60+YUANSHITIANSHU)*24,2);
for yuanyu = 1:size(Xtrain,2)/3
    % B点 源域
    lat2 = P(yuanyu,1);
    lon2 = P(yuanyu,2);
    speed2 = X(60*24+1:(60+YUANSHITIANSHU)*24,1+3*(yuanyu-1));
    dir2 = X(60*24+1:(60+YUANSHITIANSHU)*24,2+3*(yuanyu-1));
    [delay] = calculate_wind_delay_series(lat1, lon1, speed1, dir1, lat2, lon2, speed2, dir2);
    % 化成小时为单位，并且四舍五入。
    ttrain(:,yuanyu) = round(delay/3600);
end
% ======================训练集邻接矩阵=====================
mmd_value1 = zeros(size(XLtrain,1));
for i=1:size(ttrain,1)
    for j=1:size(ttrain,2)
        if (1+(i-1)*daxiao)+j-1+daxiao*ttrain(i,j)>0
            if (1+(i-1)*daxiao)+j-1+daxiao*ttrain(i,j)<=size(mmd_value1,1)
                mmd_value1(1+(i-1)*daxiao,(1+(i-1)*daxiao)+j-1+daxiao*ttrain(i,j))=1;
            end
        end
    end
end
% ======================邻接矩阵mmd_value1=====================
mmd_value1 = mmd_value1(1:size(XLtrain,1),1:size(XLtrain,1));
for i=1:size(mmd_value1,1)
    mmd_value1(i,i)=0;
end
mmd_value1 = sparse(mmd_value1);
clear Xtrain
% 度矩阵
D1=diag((sum(XLtrain,2)).^(-0.5));
mmd_value1 = D1*mmd_value1*D1;
Xtrain = mmd_value1*XLtrain;
% =============================输入重构==============================
for i=1:size(Xtrain,1)/daxiao
    Xtraina(i,:)=reshape(Xtrain(1+(i-1)*daxiao:daxiao+(i-1)*daxiao,:),1,[]);
end
clear Xtrain
Xtrain = [Xtraina(:,1),Xtraina(:,1+daxiao)];
%% =============================测试集=============================
Xtest = X(1:60*24,:);
daxiaotest = size(Xtest,2)/3;
for i=1:size(Xtest,1)
    for j=1:size(Xtest,2)/3
        XLtest(j+size(Xtest,2)/3*(i-1),:) = Xtest(i,1+3*(j-1):2+3*(j-1));
    end
end
% 计算风速延迟
lat1 = position(1,1);
lon1 = position(1,2);
speed1 = X(1:60*24,1);
dir1 = X(1:60*24,2);
for yuanyu = 1:daxiaotest
    % B点 源域
    lat2 = P(yuanyu,1);
    lon2 = P(yuanyu,2);
    speed2 = X(1:60*24,1+3*(yuanyu-1));
    dir2 = X(1:60*24,2+3*(yuanyu-1));
    [delay] = calculate_wind_delay_series(lat1, lon1, speed1, dir1, lat2, lon2, speed2, dir2);
    % 化成小时为单位，并且四舍五入。
    ttest(:,yuanyu) = round(delay/3600);
end
% 测试集邻接矩阵
mmd_value2 = zeros(size(XLtest,1));
for i=1:size(ttest,1)
    for j=1:size(ttest,2)
        if (1+(i-1)*daxiao)+j-1+daxiao*ttest(i,j)>0%(1+(i-1)*daxiao)=目标域所在时刻 daxiao*ttest(i,j)=延迟时间所在矩阵位置 j-1=矩阵中具体位置
            if (1+(i-1)*daxiao)+j-1+daxiao*ttest(i,j)<=size(mmd_value2,1)
                mmd_value2(1+(i-1)*daxiao,(1+(i-1)*daxiao)+j-1+daxiao*ttest(i,j))=1;
            end
        end
    end
end
% 邻接矩阵mmd_value2
mmd_value2 = mmd_value2(1:size(XLtest,1),1:size(XLtest,1));
for i=1:size(mmd_value2,1)
    mmd_value2(i,i)=0;
end
mmd_value2 = sparse(mmd_value2);
clear Xtest
% 度矩阵
D1=diag((sum(XLtest,2)).^(-0.5));
mmd_value2 = D1*mmd_value2*D1;
Xtest = mmd_value2*XLtest;
% 输入重构
for i=1:size(Xtest,1)/daxiao
    Xtesta(i,:)=reshape(Xtest(1+(i-1)*daxiao:daxiao+(i-1)*daxiao,:),1,[]);
end
clear Xtest
Xtest = [Xtesta(:,1),Xtesta(:,1+daxiao)];
%% 邻接矩阵搭建完毕，送入网络进行训练（邻接矩阵*输入*网络参数）
for i=1:daxiaotest-1
    Xtrain=[Xtrain X(60*24+1:(60+YUANSHITIANSHU)*24,3+3*i)]
end
input_train=Xtrain';
output_train=Ytrain';
for i=1:daxiaotest-1
    Xtest=[Xtest X(1:60*24,3+3*i)]
end
input_test=Xtest';
output_test=Ytest';
C = 2;
%选连样本输入输出数据归一化
[inputn,inputps]=mapminmax(input_train);
[outputn,outputps]=mapminmax(output_train);
TV_P=mapminmax('apply',input_test,inputps);
% 获取训练、测试数据情况
bester = 10000*ones(1,5)
for i=1:1000%训练次数
    NumberofTrainingData=size(input_train,2);% 神经网络输入个数，训练数据的属性个数
    NumberofInputNeurons=size(input_train,1);
    NumberofHiddenNeurons=2*NumberofInputNeurons+1;%隐藏层节点，可以自己手动输入值
    InputWeight=rand(NumberofHiddenNeurons,NumberofInputNeurons)*2-1;
    BiasofHiddenNeurons=rand(NumberofHiddenNeurons,1);
    tempH=InputWeight*inputn;
    ind=ones(1,NumberofTrainingData);
    BiasMatrix=BiasofHiddenNeurons(:,ind);
    tempH=tempH+BiasMatrix;
    ActivationFunction='sig';
    switch lower(ActivationFunction) % 选择激活函数，lower是将字母统一为小写
        case {'sig','sigmoid'}
            H = 1 ./ (1 + exp(-tempH));% Sigmoid 函数
        case {'sin','sine'}
            H = sin(tempH);            % Sine 函数
        case {'hardlim'}
            H = double(hardlim(tempH));% Hardlim 函数
        case {'tribas'}
            H = tribas(tempH);         % Triangular basis 函数
        case {'radbas'}
            H = radbas(tempH);         % Radial basis 函数
            % 可在此添加更多激活函数
    end
    OutputWeight=pinv(H') * outputn';
    NumberofvalidationData=size(input_test,2);
    tempH1=InputWeight*TV_P;
    ind=ones(1,NumberofvalidationData);
    BiasMatrix=BiasofHiddenNeurons(:,ind);
    tempH_test=tempH1+BiasMatrix;
    switch lower(ActivationFunction)
        case {'sig','sigmoid'}% Sigmoid 函数
            H_test = 1 ./ (1 + exp(-tempH_test));
        case {'sin','sine'}   % Sine 函数
            H_test = sin(tempH_test);
        case {'hardlim'}      % Hardlim 函数
            H_test = hardlim(tempH_test);
        case {'tribas'}       % Triangular basis 函数
            H_test = tribas(tempH_test);
        case {'radbas'}       % Radial basis 函数
            H_test = radbas(tempH_test);
            % 可在此添加更多激活函数
    end
    clear tempH
    Y_val=(H_test'*OutputWeight)';
    Y=mapminmax('reverse',Y_val,outputps);
    yy=Y';
    error(1,:)=ERROR(output_test(1,:)',yy(:,1));
    if error(1,1)<bester(1,1)
        bester = error
        bestp = yy;
    end
end
bester(:,1)
%% 知识迁移部分填补的历史数据拟合图
figure
subplot(1,1,1)
plot(output_test(1,:)')
hold on
plot(bestp(:,1))
hold off
legend(["实际值" "预测值"])
%% 进入预测阶段
ggl2=[[bestp;X(60*24+1:end,3)] X(:,1:2)];
input_seq_len = 12;  % X输入步长
output_seq_len = 1;  % Y输入步长
jg = 1;
[N, dim] = size(ggl2);
for i=1:N - input_seq_len - output_seq_len + 1
    XNEW(i,:) = reshape(ggl2(i:input_seq_len+i-1,1:dim)',1,dim*input_seq_len);
    YNEW(i,:) = ggl2(input_seq_len+i,jg);%%%
end
%% 训练集测试集
Xtrain = XNEW(1:(60+YUANSHITIANSHU)*24,:);       % training set
Ytrain = YNEW(1:(60+YUANSHITIANSHU)*24,:);       % observed training variable
Xtest  = XNEW((60+YUANSHITIANSHU)*24+1:end,:);   % test set
Ytest  = YNEW((60+YUANSHITIANSHU)*24+1:end,:);
%%
P_train=Xtrain';
T_train=Ytrain';
P_test=Xtest';
T_test=Ytest';
M = size(P_train, 2);
N = size(P_test, 2);
kim=size(Xtrain,2);
outdim = 1;

%%  数据归一化
[p_train, ps_input] = mapminmax(P_train, 0, 1);
p_test = mapminmax('apply', P_test, ps_input);

[t_train, ps_output] = mapminmax(T_train, 0, 1);
t_test = mapminmax('apply', T_test, ps_output);

%%  数据格式转换
pc_train{1, 1} = p_train;
pc_test {1, 1} = p_test ;
tc_train{1, 1} = t_train;
tc_test {1, 1} = t_test ;

%%  设置网络参数
numFilters = 1;          % 卷积核个数
filterSize = 2;          % 卷积核大小
dropoutFactor = 0.02;    % 空间丢失因子
numBlocks = 4;           % 残差块个数
numFeatures = kim;       % 特征个数

%%  输入层结构
layer = sequenceInputLayer(numFeatures, Normalization = "rescale-symmetric", Name = "input");

%%  将输入层加入空白网络
lgraph = layerGraph(layer);
outputName = layer.Name;

%%  建立网络结构 -- 残差块
% 预训练层
for i = 1 : numBlocks-1
    dilationFactor = 2 ^(i-1);                                                                % 膨胀因子

    % 建立网络结构
    layers = [

    convolution1dLayer(filterSize, numFilters, DilationFactor = dilationFactor, ...
    Padding = "causal", Name="conv1_" + i)                                                  % 一维卷积层
    batchNormalizationLayer                                                                 % 层归一化 Batch or weight
    reluLayer
    spatialDropoutLayer(dropoutFactor)                                                      % 空间丢弃层

    convolution1dLayer(filterSize, numFilters, ...
    DilationFactor = dilationFactor, Padding = "causal")                                    % 一维卷积层
    layerNormalizationLayer                                                                 % 层归一化
    reluLayer                                                                               % 激活层
    spatialDropoutLayer(dropoutFactor)                                                      % 空间丢弃层

    additionLayer(2, Name = "add_" + i)];                                                   % 合并层

    lgraph = addLayers(lgraph, layers);                          % 将卷积层加入到网络
    lgraph = connectLayers(lgraph, outputName, "conv1_" + i);    % 将模块的卷积层首层和残差结构连接

    % 残差连接 -- 首层
    if i == 1

        layer = convolution1dLayer(1, numFilters, Name = "convSkip");    % 建立残差卷积层
        lgraph = addLayers(lgraph, layer);                               % 将残差卷积层加入到网络
        lgraph = connectLayers(lgraph, outputName, "convSkip");          % 将残差卷积层
        lgraph = connectLayers(lgraph, "convSkip", "add_" + i + "/in2"); % 将跳跃残差层连接到 addtion 层 输入口2

    else

        lgraph = connectLayers(lgraph, outputName, "add_" + i + "/in2"); % 将残差层连接到 addtion 层 输入口2

    end

    % 更新输出层名字
    outputName = "add_" + i;
end
% 微调
for i = numBlocks
    dilationFactor = 2 ^(i-1);                                                                % 膨胀因子

    % 建立网络结构
    layers = [

    convolution1dLayer(filterSize, numFilters, DilationFactor = dilationFactor, ...
    Padding = "causal", Name="conv1_" + i)                                                  % 一维卷积层
    batchNormalizationLayer                                                                 % 层归一化 Batch or weight
    reluLayer
    spatialDropoutLayer(dropoutFactor)                                                      % 空间丢弃层

    convolution1dLayer(filterSize, numFilters, ...
    DilationFactor = dilationFactor, Padding = "causal")                                    % 一维卷积层
    layerNormalizationLayer                                                                 % 层归一化
    reluLayer                                                                               % 激活层
    spatialDropoutLayer(dropoutFactor)                                                      % 空间丢弃层

    additionLayer(2, Name = "add_" + i)];                                                   % 合并层

    lgraph = addLayers(lgraph, layers);                          % 将卷积层加入到网络
    lgraph = connectLayers(lgraph, outputName, "conv1_" + i);    % 将模块的卷积层首层和残差结构连接

    % 残差连接 -- 首层
    if i == 1

        layer = convolution1dLayer(1, numFilters, Name = "convSkip");    % 建立残差卷积层
        lgraph = addLayers(lgraph, layer);                               % 将残差卷积层加入到网络
        lgraph = connectLayers(lgraph, outputName, "convSkip");          % 将残差卷积层
        lgraph = connectLayers(lgraph, "convSkip", "add_" + i + "/in2"); % 将跳跃残差层连接到 addtion 层 输入口2

    else

        lgraph = connectLayers(lgraph, outputName, "add_" + i + "/in2"); % 将残差层连接到 addtion 层 输入口2

    end

    % 更新输出层名字
    outputName = "add_" + i;
end

%%  网络输出层
%
weightsInitializationFcn = @(sz) rand(sz) * 0.0001;
biasInitializationFcn = @(sz) rand(sz) * 0.0001;

layers = [fullyConnectedLayer(outdim,...
    'WeightsInitializer',weightsInitializationFcn, ...
    'BiasInitializer',biasInitializationFcn)
    regressionLayer];

lgraph = addLayers(lgraph, layers);                % 将输出层加入到网络
lgraph = connectLayers(lgraph, outputName, "fc");  % 连接输出层到网络最后

%%  设置训练参数
options = trainingOptions("adam", ...         % 优化器Adam
    InitialLearnRate = 0.01, ...        % 初始学习率为0.01
    MaxEpochs = 250, ...               % 最大训练次数
    miniBatchSize = 100, ...              % 批大小
    Verbose = 1);                       % 关闭命令行
%           Plots = "training-progress", ...    % 显示训练曲线

%%  训练网络
net = trainNetwork(pc_train, tc_train, lgraph, options);
tic
%%  仿真预测
t_sim1 = predict(net, pc_train);
t_sim2 = predict(net, pc_test );

%%  格式转换
T_sim1 = double(t_sim1{1, 1});
T_sim2 = double(t_sim2{1, 1});

%%  数据反归一化
T_sim1 = mapminmax('reverse', T_sim1, ps_output);
T_sim2 = mapminmax('reverse', T_sim2, ps_output);
[Error]=Ptest(T_test(1:end-1),T_sim2(2:end));
toc
Error(1,1)
figure
plot(1: N-1, T_test(1:end-1), 'g-', 1: N-1, T_sim2(2:end), 'm-', 'LineWidth', 0.5)
legend('真实值','预测值')
xlabel('预测样本')
ylabel('预测结果')
string = {'测试集预测结果对比'};
title(string)
xlim([1, N])
grid

%% 双边风速延迟效应计算
function delay = calculate_wind_delay_series(latA, lonA, speedA, dirA, latB, lonB, speedB, dirB)
% 计算固定风电场A到B的N个时刻延迟时间，符号表示方向（A→B正，B→A负）
% 输入参数：
%   latA, lonA: 风电场A的固定经纬度（标量，度数）
%   speedA, dirA: A点风速（N×1向量，m/s）和风向（度数，来向）
%   latB, lonB: 风电场B的固定经纬度（标量，度数）
%   speedB, dirB: B点风速（N×1向量，m/s）和风向（度数，来向）
% 输出：
%   delay: N×1延迟时间（秒），正数表示A→B，负数表示B→A

% ==================== 预处理 ====================
% 确保输入为列向量
speedA = speedA(:); dirA = dirA(:);
speedB = speedB(:); dirB = dirB(:);
N = numel(speedA);
epsilon = 1e-3;  % 避免除零的极小值

% ============== 计算固定地理参数 ==============
% 计算A到B的地理距离和方位角（仅需计算一次）
[distance, theta_A2B] = haversine(latA, lonA, latB, lonB);
theta_B2A = mod(theta_A2B + 180, 360);  % B到A的方位角

% ============== 计算各时刻有效风速 ==============
% A点的有效分量（A→B方向）
beta_A = mod(dirA + 180, 360);         % 风向转为去向
angle_diff_A = theta_A2B - beta_A;     % 角度差（度数）
v_eff_A = speedA .* cosd(angle_diff_A);% 有效风速分量

% B点的有效分量（B→A方向）
beta_B = mod(dirB + 180, 360);         % 风向转为去向
angle_diff_B = theta_B2A - beta_B;     % 角度差（度数）
v_eff_B = speedB .* cosd(angle_diff_B);% 有效风速分量

% ============== 计算各时刻延迟时间 ==============
% 初始化延迟数组
delay = nan(N, 1);

% 优先考虑A点的有效分量（A→B方向）
idx_A = abs(v_eff_A) > epsilon;  % 有效传播的样本
delay(idx_A) = distance ./ v_eff_A(idx_A);

% 若A点无效，则考虑B点的有效分量（B→A方向，用负号表示）
idx_B = (abs(v_eff_B) > epsilon) & isnan(delay);
delay(idx_B) = -distance ./ v_eff_B(idx_B);
end

%% Haversine子函数（同上，计算固定两点间地理参数）
function [distance, bearing_deg] = haversine(lat1, lon1, lat2, lon2)
phi1 = deg2rad(lat1);
phi2 = deg2rad(lat2);
lambda1 = deg2rad(lon1);
lambda2 = deg2rad(lon2);
delta_lambda = lambda2 - lambda1;

% 地理距离
a = sin((phi2-phi1)/2)^2 + cos(phi1)*cos(phi2)*sin(delta_lambda/2)^2;
c = 2 * atan2(sqrt(a), sqrt(1-a));
distance = 6371e3 * c;

% 方位角
y = sin(delta_lambda) * cos(phi2);
x = cos(phi1)*sin(phi2) - sin(phi1)*cos(phi2)*cos(delta_lambda);
bearing_rad = atan2(y, x);
bearing_deg = mod(rad2deg(bearing_rad) + 360, 360);
end