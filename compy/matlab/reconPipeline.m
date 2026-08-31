function [images] = reconPipeline(dicomDir, logNumber, config, varargin)
%reconPipeline executes a whole pipeline of reconstruction using the remmi toolbox.
%    
%   Inputs:
%   dicomDir: Directory where the dicom files are stored
%   logNumber: Log number (e.g. "M0953")
%   config: Path to the json file with the filtering criteria
%           Right now only uses the ProtocolName
%   varargin: Optional parameters
%     - apodize_fn: Apodization function (As an string)
%     - matrix_sz: Output matrix size (As a vector)
%
%   Outputs:
%   images: Struct with the reconstructed images
%   - images.spath: dicom directory
%   - images.exps: list of experiments
%   - images.img: reconstructed images
%   - images.labels: Meaning of every dimension of the image
%   - images.pars: Information about the experiment
%   - images.imgSize: Image size
%
% TODO:
%   Set-up so from config we can define an apodization function/matrix size
%
%   Author: mcbo@dtu.dk

% path = fullfile(strcat(dicomDir, "\", logNumber, "*"));
path = fullfile(dicomDir, strcat(logNumber, "*"));
folders = dir(path);

try
    subject = fullfile(folders(end).folder, folders(end).name, '/');
catch
    error(strcat("File ", path, " not found"));
end

% Check the studies
study = remmi.vendors.autoVendor(subject);
exps = study.list();

% Read the filtering json
fid = fopen(config); 
raw = fread(fid,inf); 
str = char(raw'); 
fclose(fid); 
selectedFilters = jsondecode(str);

selectedData = selectedFilters.descriptions;
selectedExps = [];

for i = 1:length(selectedData)
    selectedProtocolName = selectedData(i).criteria.ProtocolName;
    matches = find(cellfun(@length, regexp(exps.name, selectedProtocolName)));
    selectedExps = [selectedExps, matches];
end

info.spath = subject;
info.exps = selectedExps;

if ~isempty(varargin)
    for vararginIndex = 1:length(varargin)
        if strcmp(varargin{vararginIndex}, 'apodize_fn')
            opts.apodize_fn = str2func(varargin{vararginIndex+1});
        elseif strcmp(varargin{vararginIndex}, 'matrix_sz')
            opts.matrix_sz = varargin{vararginIndex+1};
        end
    end
    images = remmi.recon(info, opts);
else
    images = remmi.recon(info);
end
end