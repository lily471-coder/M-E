function [designTraffic,designAADT] = trafficSimulator(timestamp,AADTBaseYear,AADTGrowthRate,AADTMonthlyDistr,AADTDailyDistr,AADTHourlyDistr)
% [designTraffic,designAADT] = trafficSimulator(timeStamp,AADTBaseYear,AADTGrowthRate,AADTDatilyDistr,AADTHourlyDistr);
%Auxiliary function to calculate the total number of vehicles over the pavement's design period
% ADAPTED FOR 24H DAILY TIMESTEP (ONLY 06:00 DAILY SAMPLING, NO DAY/NIGHT SPLIT)
% OUTPUT: 
%  designTraffic::  Matrix sized [timestamp x number of vehicle categories]
%                   with FULL 24-hour daily traffic per category   
%  designAADT   ::  Matrix sized (1+number of vehicle cats x design years)  
%                   with the yearly AADTs
%
%update 2019-03-19:
%   Changelog:: Corrected AADT asignation for each timestamp (was only bringing AADT for cars, and not for all vehicle categories)
%update 2019-03-15: Corrected an error in the extrapolation (linear growth instead of power)
%update 2018-06-20: Originally split into 12h day/night slices
%UPDATE 2026: Rewrite for 24h single daily timestep, remove day/night split logic

%% 1 - initialize output
numVehicleCats = length(AADTBaseYear);
n = length(timestamp);

designTraffic = zeros(n,numVehicleCats);
initialYear = datevec(timestamp(1));
lastYear = datevec(timestamp(end));

%% 2 - apply the yearly increase rate to AADT to obtain future traffic volumes
auxTime = initialYear:1:lastYear;
nAT = length(auxTime);

auxAADT = zeros(numVehicleCats,nAT);
auxAADT(:,1) = AADTBaseYear;
%auxAADT rows = vehicle categories; columns = years;
for k = 2:nAT
    auxAADT(:,k) = auxAADT(:,k-1).*((1+AADTGrowthRate));
end

%% Precompute total daily hour ratio (sum night+day+late night percentage columns)
% AADTHourlyDistr col1=late night, col2=day, col3=early night
dailyTotalHourFactor = sum(AADTHourlyDistr, 2);  

%% 3 - scan timestamp vector (24h daily step, only 06:00 points)
for k = 1 :n
    auxDate = datevec(timestamp(k));
    locateTPDA = find(auxTime == auxDate(1));
    TPDA = auxAADT(:,locateTPDA);  % AADT per category for current year
        
    % Monthly + weekly day correction factors
    thisMonthFactor = AADTMonthlyDistr(:,auxDate(2));
    whatDayIsIt = weekday(timestamp(k));
    thisDayFactor   = AADTDailyDistr(:,whatDayIsIt);
    
    % 24h总流量：年AADT × 月系数 × 周日系数 × 全天小时系数总和 /100
    trafficThisDay = TPDA .* thisMonthFactor .* thisDayFactor .* dailyTotalHourFactor / 100;
    
    designTraffic(k,:) = trafficThisDay';    
end

designAADT = [auxTime; auxAADT];

end