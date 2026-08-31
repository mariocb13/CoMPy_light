function [output] = remmiqMT(inFile, inMask, inversionTimes, delayTime, axisLabels)
% REMMIMWF Pipeline for a BPF fitting

% Input data
dset = struct();
dset.img     = double(niftiread(inFile));
dset.imgsize = size(dset.img);
dset.pars.ti = inversionTimes;
dset.pars.td = delayTime;
dset.labels  = axisLabels;
dset.mask    = logical(niftiread(inMask));

output = remmi.ir.qmt(dset);
end

