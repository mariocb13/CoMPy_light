function bm = bmatBrukerStandardDTI(pp)
% Stored in the PVM_DwBMat Parameter
% For more information check the Bruker Manual (pp. 253)
%
% PVM_DwBMat represents the b-matrix in the coordinate system defined by 
% the read-, phase-, and slice-encoding directions.
% the b-matrix is also stored for other coordinate systems in the following
% parameters:
% - PVM_DwBMatImag – Image coordinate system: image left to right, image 
% top to bottom, into the screen
% - PVM_DwBMatMag – Magnet coordinate system, physical direction of X-, Y-, 
% and Z-gradients
% - PVM_DwBMatPat – Patient coordinate system in Dicom convention: right 
% to left, anterior to posterior, feet to head

N_DW = pp.methpars.PVM_DwNDiffExp;
b = reshape(pp.methpars.PVM_DwBMat, [3, 3, N_DW]);

bm = zeros(7, N_DW);
for n=1:N_DW
    bm(:, n) =  [diag(b(:,:,n));diag(b(:,:,n),-1);diag(b(:,:,n),-2);1];
end

end

