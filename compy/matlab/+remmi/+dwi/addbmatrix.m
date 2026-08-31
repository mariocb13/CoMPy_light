function dset = addbmatrix(dset)
% dset = addbmatrix(dset)
%   adds bmatrix to a datset
%
%       output: dset contains all the original contents, plus dset.bmat
%
% Kevin Harkins & Mark Does, Vanderbilt University
% for the REMMI Toolbox

if contains(dset.pars.sequence, "sliceDtiStandard")
    dset.bmat = remmi.vendors.bmatBrukerStandardDTI(dset.pars);
else
    dset.bmat = remmi.vendors.bmatBruker(dset.pars);
end

end