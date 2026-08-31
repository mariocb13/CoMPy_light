function [output] = remmiMWF(inFile, inMask, echoTimes, axisLabels, regtyp, ...
    regadj, regweight, minT2, maxT2, Npc, lb_mwf, ub_mwf, fixedT1, mintheta, ...
    maxtheta, numbertheta)
% REMMIMWF Pipeline for making a MWF fitting

% Input data
dset = struct();
dset.img     = niftiread(inFile);
dset.imgsize = size(dset.img);
dset.pars.te = echoTimes;
dset.labels  = axisLabels;
dset.mask    = logical(niftiread(inMask));

% Analysis set-up
[metrics,fitting,analysis] = remmi.mse.mT2options;
metrics = rmfield(metrics,'gmT2');
metrics = rmfield(metrics,'MWF');

fitting.B1fit     = 'y';
fitting.regtyp    = regtyp;
fitting.regadj    = regadj;
fitting.regweight = regweight;
fitting.rangeT    = [double(minT2), double(maxT2)];
fitting.numberT   = Npc;

fitting.rangetheta  = [double(mintheta), double(maxtheta)]; % Fit flip angle
fitting.numbertheta = numbertheta;
fitting.fixedT1     = double(fixedT1); % based on previous IR analysis

analysis.tolextract = 0;
metrics.MWF = @(out)remmi.mse.calcT2frac(out,lb_mwf,ub_mwf); 
metrics.S   = @(out)out.S;
metrics.SNR = @(out)out.SNR;
metrics.B1  = @(out)out.theta;

output = remmi.mse.mT2(dset,metrics,fitting,analysis);
end

