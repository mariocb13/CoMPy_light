function [images] = reconPipelineV2(dicomDir, subject, protocolName, varargin)
    %reconPipeline executes a whole pipeline of reconstruction using the remmi toolbox.
    %    
    %   Inputs:
    %   dicomDir: Directory where the dicom files are stored
    %   subject: Subject name
    %   protocolName: ProtocolName to be reconstructed (This is the name that we write in the bruker scanner)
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
    %   Author: mcbo@dtu.dk
    
    path = fullfile(dicomDir, [subject '*']);
    folders = dir(path);
    subject = fullfile(folders(end).folder, folders(end).name, '/');
    
    % Check the studies
    study = remmi.vendors.autoVendor(subject);
    exps = study.list();
    
    % Find the selected experiment
    selectedProtocolName = protocolName;
    matches = find(cellfun(@length, regexp(exps.name, selectedProtocolName)));
    selectedExps = [matches];
    
    info.spath = subject;
    info.exps = selectedExps(end);
    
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