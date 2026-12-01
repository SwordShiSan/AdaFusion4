clc
clear all

%dataset_types = {"MSRS","FMB","M3FD"};
%dataset_types = {"M3FD"};
dataset_types = {"LLVIP"};

% LLVIP test_choose/ Others test
base_ir_dir = "/nas/lailihao103/datasets/%s/test/inf/"; % Folder where infrared images are located
base_vi_dir = "/nas/lailihao103/datasets/%s/test/vis/"; % Folder where visible images are located

%base_fileFolder='/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/DeFusion/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/DeFusion/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/DeFusion/%s.csv'; % File name for writing metrics to excel

%base_fileFolder='/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/MetaFusion/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/MetaFusion/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/MetaFusion/%s.csv'; % File name for writing metrics to excel

%base_fileFolder='/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/CAF_IVIF/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/CAF_IVIF/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/CAF_IVIF/%s.csv'; % File name for writing metrics to excel

%base_fileFolder='/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/EMMA/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/EMMA/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/EMMA/%s.csv'; % File name for writing metrics to excel

%base_fileFolder='/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/Text-DiFuse/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/Text-DiFuse/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/Text-DiFuse/%s.csv'; % File name for writing metrics to excel

%base_fileFolder='/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/TextIF/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/TextIF/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/TextIF/%s.csv'; % File name for writing metrics to excel

%base_fileFolder='/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/Mask-DiFuser/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/Mask-DiFuser/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/Mask-DiFuser/%s.csv'; % File name for writing metrics to excel

%base_fileFolder='/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/ControlFusion/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/ControlFusion/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/ControlFusion/%s.csv'; % File name for writing metrics to excel

%base_fileFolder='/nas/lailihao103/projects/AdaFusion3/experiments/test/20251229-105520_DualMoECrossEncoder/%s'; % Folder where infrared images or visible images are located
%base_Fused_dir = '/nas/lailihao103/projects/AdaFusion3/experiments/test/20251229-105520_DualMoECrossEncoder/%s'; % Folder where fused images are located
%base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/Ours/20251229-105520_DualMoECrossEncoder/%s.csv'; % File name for writing metrics to excel

base_fileFolder='/nas/lailihao103/projects/AdaFusion3/experiments/test/20260105-170404_DualMoEEncoder_MoECrossFusionDecoder_4_1/%s'; % Folder where infrared images or visible images are located
base_Fused_dir = '/nas/lailihao103/projects/AdaFusion3/experiments/test/20260105-170404_DualMoEEncoder_MoECrossFusionDecoder_4_1/%s'; % Folder where fused images are located
base_file_name = '/nas/lailihao103/projects/AdaFusion3/metirc/fusion_metric/Ours/20260105-170404_DualMoEEncoder_MoECrossFusionDecoder_4_1/%s.csv'; % File name for writing metrics to excel

for idx = 1:length(dataset_types)
    dataset = dataset_types{idx};

    % 使用模板生成本次数据集对应路径
    fileFolder = sprintf(base_fileFolder, dataset);
    Fused_dir  = sprintf(base_Fused_dir, dataset);
    file_name  = sprintf(base_file_name, dataset);

    ir_dir  = sprintf(base_ir_dir, dataset);
    vi_dir  = sprintf(base_vi_dir, dataset);

    % ===== 核心：自动创建文件夹 =====
    out_dir = fileparts(file_name);   % 提取父目录
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    easy = 1; % easy = 1 means that the test runs are not time-consuming metrics, easy = 0 means that the test is time-consuming metrics
    row_name1 = 'row1';
    row_data1 = 'row2';

    names = {'Ours'};
    method_name = cellstr(names(1));
    row = 'A';
    row_name = strrep(row_name1, 'row', row);
    row_data = strrep(row_data1, 'row', row);

    llvip_source_ext = '.jpg';

    % LLVIP: ControlFusion and Text-IF and Ours
    %dirOutput=dir(fullfile(fileFolder,'*.png')); % the suffix name of the source and fused images
    % LLVIP: Others
    %dirOutput=dir(fullfile(fileFolder,'*.jpg')); % the suffix name of the source and fused images

    % MSRS,FMB,M3FD
    dirOutput=dir(fullfile(fileFolder,'*.png')); % the suffix name of the source and fused images
    fileNames = {dirOutput.name};
    [m, num] = size(fileNames);

    EN_set = [];    SF_set = [];SD_set = [];PSNR_set = [];
    MSE_set = [];MI_set = [];VIF_set = []; AG_set = [];
    CC_set = [];SCD_set = []; Qabf_set = [];
    SSIM_set = []; MS_SSIM_set = [];
    Nabf_set = [];FMI_pixel_set = [];
    FMI_dct_set = []; FMI_w_set = [];
    for j = 1:num

        % LLVIP测试专用
        [~, baseName, ~] = fileparts(fileNames{j});
        fileName_source_ir = fullfile(ir_dir, [baseName llvip_source_ext]);
        fileName_source_vi = fullfile(vi_dir, [baseName llvip_source_ext]);

        %fileName_source_ir = fullfile(ir_dir, fileNames{j});
        %fileName_source_vi = fullfile(vi_dir, fileNames{j});

        fileName_Fusion = fullfile(Fused_dir, fileNames{j});
        ir_image = imread(fileName_source_ir);
        vi_image = imread(fileName_source_vi);
        fused_image   = imread(fileName_Fusion);
        if size(ir_image, 3)>2
            ir_image = rgb2gray(ir_image);
        end

        if size(vi_image, 3)>2
            vi_image = rgb2gray(vi_image);
        end

        if size(fused_image, 3)>2
            fused_image = rgb2gray(fused_image);
        end
        [m, n] = size(fused_image);
    %     fused_image = fused_image(7:m-6, 7:n-6);
        ir_size = size(ir_image);
        vi_size = size(vi_image);
        fusion_size = size(fused_image);
        if length(ir_size) < 3 & length(vi_size) < 3
            [EN, SF,SD,PSNR,MSE, MI, VIF, AG, CC, SCD, Qabf, Nabf, SSIM, MS_SSIM, FMI_pixel, FMI_dct, FMI_w] = analysis_Reference(fused_image,ir_image,vi_image, easy);
            EN_set = [EN_set, EN];SF_set = [SF_set,SF];SD_set = [SD_set, SD];PSNR_set = [PSNR_set, PSNR];
            MSE_set = [MSE_set, MSE];MI_set = [MI_set, MI]; VIF_set = [VIF_set, VIF];
            AG_set = [AG_set, AG]; CC_set = [CC_set, CC];SCD_set = [SCD_set, SCD];
            Qabf_set = [Qabf_set, Qabf]; Nabf_set = [Nabf_set, Nabf];
            SSIM_set = [SSIM_set, SSIM]; MS_SSIM_set = [MS_SSIM_set, MS_SSIM];
            FMI_pixel_set = [FMI_pixel_set, FMI_pixel]; FMI_dct_set = [FMI_dct_set,FMI_dct];
            FMI_w_set = [FMI_w_set, FMI_w];
        else
            disp('unsucessful!')
            disp( fileName_Fusion)
        end
        fprintf('Fusion Method:%s, Image Name: %s\n', cell2mat(method_name), fileNames{j})
    end
    if easy ==1
        title={'EN','SF','SD','PSNR','MSE','MI','VIF','AG','CC','SCD','Qabf'};
        result_table=table(EN_set',SF_set',SD_set',PSNR_set',MSE_set',MI_set',VIF_set',AG_set',CC_set',SCD_set',Qabf_set','VariableNames',title);
        %title={'EN','SF','SD','PSNR','MSE','SSIM','MI','VIF','AG','CC','SCD','Qabf'};
        %result_table=table(EN_set',SF_set',SD_set',PSNR_set',MSE_set',SSIM_set',MI_set',VIF_set',AG_set',CC_set',SCD_set',Qabf_set','VariableNames',title);
        writetable(result_table, file_name);
    else
        xlswrite(file_name, method_name,'Nabf',row_name)
        xlswrite(file_name, method_name,'SSIM',row_name)
        xlswrite(file_name, method_name,'MS_SSIM',row_name)
        xlswrite(file_name, method_name,'FMI_pixel',row_name)
        xlswrite(file_name, method_name,'FMI_dct',row_name)
        xlswrite(file_name, method_name,'FMI_w',row_name)

        xlswrite(file_name,Nabf_set','Nabf',row_data)
        xlswrite(file_name,SSIM_set','SSIM',row_data)
        xlswrite(file_name,MS_SSIM_set','MS_SSIM',row_data)
        xlswrite(file_name,FMI_pixel_set','FMI_pixel',row_data)
        xlswrite(file_name,FMI_dct_set','FMI_dct',row_data)
        xlswrite(file_name,FMI_w_set','FMI_w',row_data)
    end

    % === 本次 dataset 完成提示
    fprintf('Finished dataset: %s -> saved to: %s\n', dataset, file_name);

end % for dataset loop

fprintf('All datasets processed.\n');

