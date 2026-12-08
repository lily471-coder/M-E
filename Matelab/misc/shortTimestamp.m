function shortTime = shortTimestamp(longTime)
%function shortTime = shortTimestamp(longTime)
%
%Auxiliary function to convert the hourly time series to ONE daily point (6AM, 24h step)
auxMat = datevec(longTime);

% 原：interestingPos = find(auxMat(:,4) == 6 | auxMat(:,4) == 18);
% 修改：只取每日6点，24h单步
interestingPos = find(auxMat(:,4) == 6);  
shortTime = longTime(interestingPos);

end  %endfunction