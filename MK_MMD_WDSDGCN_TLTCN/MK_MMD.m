% clear
% clc
% load DATA2018-1-3.mat
% X=[BR GEM GW HR HS];
% sigma_list = [0.1 1 10 100]
% [mkmmd_value, mmd2_values] = MKMMD(X(:,1), X(:,4),sigma_list)
function [mkmmd_value, mmd2_values] = MKMMD(X, Y,sigma_list)
    % 合并数据以计算中位数距离
    Z = [X; Y];
    pairwise_dist = pdist(Z);
    median_dist = median(pairwise_dist);
    
    % 生成多核带宽参数
    % sigma_list = median_dist * [0.5, 1, 2, 4, 8];  % 可自定义倍数
    num_kernels = length(sigma_list);
    mmd2_values = zeros(1, num_kernels);  % 预分配内存
    
    % 遍历每个核计算并记录MMD²
    for k = 1:num_kernels
        sigma = sigma_list(k);
        mmd2_values(k) = single_MMD2(X, Y, sigma);
    end
    
    % 计算多核MMD²的平均值
    mkmmd_value = mean(mmd2_values);
end

function mmd2 = single_MMD2(X, Y, sigma)
    % 保持原有实现不变
    n = size(X, 1);
    m = size(Y, 1);
    
    K_XX = gaussian_kernel(X, X, sigma);
    K_YY = gaussian_kernel(Y, Y, sigma);
    K_XY = gaussian_kernel(X, Y, sigma);
    
    term1 = sum(K_XX(:)) / (n^2);
    term2 = sum(K_YY(:)) / (m^2);
    term3 = 2 * sum(K_XY(:)) / (n * m);
    mmd2 = term1 + term2 - term3;
end

function K = gaussian_kernel(X, Y, sigma)
    % 保持原有实现不变
    X_sqnorms = sum(X.^2, 2);
    Y_sqnorms = sum(Y.^2, 2);
    D = X_sqnorms + Y_sqnorms' - 2 * (X * Y');
    K = exp(-D / (2 * sigma^2));
end