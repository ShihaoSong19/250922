function [Error]=Ptest(X,Y)
% X=TE1(1,:);
% Y=TE1(2,:);
% Y=A
Error=zeros(1,9);
%% 1 RMSE 2 MAE 3 R 4 IA 5 MAPE 6 NSE 7 R方 8 sMAPE 9 SSE
% Error(1,1)=sqrt(sum((X-Y).^2)/length(X));
Error(1,1)=sqrt(mse(X-Y));
Error(1,2)=sum(abs(X-Y))/length(X);
Error(1,3)=sum((X-mean(X)).*(Y-mean(Y)))/(sqrt(sum((X-mean(X)).^2))*sqrt(sum((Y-mean(Y)).^2)));
Error(1,4)=1-(sum((X-Y).^2))/sum((abs(Y-mean(X))+abs(X-mean(X))).^2);
Error(1,5)=sum(abs((X-Y)./X))/length(X);
Error(1,6)=1-sum((X-Y).^2)/sum((X-mean(X)).^2);
Error(1,7)=1-sum((X-Y).^2)/sum((Y-mean(X)).^2);
Error(1,8)=sum(abs((X-Y)./((abs(X)+abs(Y))/2)))/length(X);
Error(1,9)=sum((X-Y).^2);
end