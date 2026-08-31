#!/usr/bin/env bash
export LC_CTYPE=C
trap control_c SIGINT # delete temp folder upon CTRL+C hit
BASEDIR=$(dirname "$0")
function cleanup
{ 
	rm -rf ${TMP_PATH} 
}
function control_c
{
  if [[ ${KEEP_TMP} -eq 0 ]]; then cleanup; fi
  exit
}

# ///////////////////////////////////////////////////////////////////////////////////////////
# //                 Université d’Aix Marseille (AMU) -
# //                 Centre National de la Recherche Scientifique (CNRS) –
# //                 Copyright © 2018 AMU, CNRS All Rights Reserved.
# //
# //     These computer program listings and specifications, herein, are
# //     the property of Université d’Aix Marseille and CNRS
# //     shall not be reproduced or copied or used in whole or in part as
# //     the basis for manufacture or sale of items without written permission.
# //     For a license agreement, please contact: <mailto: licensing@sattse.com>
# //////////////////////////////////////////////////////////////////////////////////////////

function Usage {
    cat <<USAGE
Usage:
`basename $0` -i Input4D -o Output4D

Example Case:
ihMT_MoCo.sh 	-i ihMT_in.nii -o ihMT_out.nii \\
		-R 1 -S 2,4 -D 3,5 \\
		-n 20 \\
		-t template_MT0.nii.gz,template_MTs.nii.gz,template_MTd.nii.gz \\
		-m template_MT0_mask.nii.gz,template_MTs_mask.nii.gz,template_MTd_mask.nii.gz
		

Compulsory arguments:
	-i: input 4D ihMT NIfTI image
	-o: output 4D Motion Corrected ihMT NIfTI image
Optional arguments:
	-n: number of threads to be used (default = ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS if defined)
	-R: comma-separated indices of MT reference volume(s) in the 4D input stack (default is 1)
	-S: comma-separated indices of MT single volumes in the 4D input stack (default is 2,4,6,...,N-1)
	-D: comma-separated indices of MT dual volumes in the 4D input stack (default is 3,5,7,...,N)
	-t: template-based skull-stripping (if not specified, BET is used)
		provide either a common one for all three modalities, or one for each (i.e. MT0, MTs, MTd)
		comma-separated paths (e.g. PathTo/TEMPLATE_MT0,PathTo/TEMPLATE_MTs,PathTo/TEMPLATE_MTd)
		note: process is way much longer, inherent to the use of the antsBrainExtraction.sh routine
	-m: corresponding mask(s)
		comma-separated paths (e.g. PathTo/TEMPLATEMASK_MT0,PathTo/TEMPLATEMASK_MTs,PathTo/TEMPLATEMASK_MTd)
	-f: BET fractional intensity threshold (0->1); default=0.5 if no template is provided
	-g: BET vertical gradient in fractional intensity threshold (-1->1); default=0 if no template is provided
	-k: keep temporary files (0/(1))

Notes: 
	- output will always have the same dimension as input
	- -R/-S/-D options are used for:
		1) specifying which MTw volumes have to be used for the target building step 
		2) appropriate multi-template-based brain extraction 
	- The main reference that should be cited when using this script:
		Soustelle et al., A Motion Correction Strategy for Multi-Contrast based 3D parametric imaging: Application to Inhomogeneous Magnetization Transfer (ihMT), xxx, 2020
		DOI: ~~~~DOI_NUMBER~~~~ 
	- Minimal requirements: 
		# ANTs (https://github.com/ANTsX/ANTs/wiki/Compiling-ANTs-on-Linux-and-Mac-OS)
		# FSL (https://fsl.fmrib.ox.ac.uk/fsl/fslwiki) for BET use
		# Bash > 4.0 (tested on Bash 4.4 & 5.0)


USAGE
    exit 1
}

# Reading command line arguments
FLAG_IDX=0
BET_g=0.0
BET_f=0.5
if [[ $# -eq 0 ]] ; then Usage && echo $USAGE ; exit 0 ; fi
while getopts "i:o:k:n:t:m:g:f:R:S:D:" OPT; do
	case $OPT in
		i)	
	INPUT_NIIPATH=$OPTARG
	;;
		o)	
	OUTPUT_NIIPATH=$OPTARG
	;;
		k)
	KEEP_TMP=$OPTARG
	;;
		n)
	N_THREADS=$OPTARG
	;;
		t)
	BET_FLAG=0
	TEMPLATES_PATH=$OPTARG
	TEMPLATES_PATH=( ${TEMPLATES_PATH//,/' '} )
	if [[ ${#TEMPLATES_PATH[@]} -eq 2 || ${#TEMPLATES_PATH[@]} -gt 3 ]]; then
		echo "---------------------------------------------------------------"
		echo "Incompatible amount of templates: provide either 1 or 3 images."
		exit
	fi
	if [ ! -z ${TEMPLATES_PATH[0]} ] && [ ! -f ${TEMPLATES_PATH[0]} ]; then
		echo "-------------------------"
	    echo "Input template not found."
	    exit
	fi

	if [ ${#TEMPLATES_PATH[@]} -gt 1 ];	then
		if [ ! -f ${TEMPLATES_PATH[1]} ] || [ ! -f ${TEMPLATES_PATH[2]} ]; then
			echo "----------------------------------------------"
			echo "At least one of the input template is missing."
			exit
		fi
	fi
	;;
		m)
	TEMPLATESMASK_PATH=$OPTARG
	TEMPLATESMASK_PATH=( ${TEMPLATESMASK_PATH//,/' '} )
	if [[ ${#TEMPLATESMASK_PATH[@]} -eq 2 || ${#TEMPLATESMASK_PATH[@]} -gt 3 ]]; then
		echo "-----------------------------------------------------------"
		echo "Incompatible amount of masks: provide either 1 or 3 images."
		exit
	fi
	if [ ! -z ${TEMPLATESMASK_PATH[0]} ] && [ ! -f ${TEMPLATESMASK_PATH[0]} ]; then
	    echo "Input mask not found."
	    exit
	fi

	if [ ${#TEMPLATESMASK_PATH[@]} -gt 1 ];	then
		if [ ! -f ${TEMPLATESMASK_PATH[1]} ] || [ ! -f ${TEMPLATESMASK_PATH[2]} ]; then
			echo "-------------------------------------------"
			echo "At least one of the input masks is missing."
			exit
		fi
	fi
	;;
		g)
	BET_g=$OPTARG
	;;
		f)
	BET_f=$OPTARG
	;;
		R)
	IDX_MT0=( ${OPTARG//,/' '} )
	;;
		S)
	IDX_MTs=( ${OPTARG//,/' '} )
	;;
		D)
	IDX_MTd=( ${OPTARG//,/' '} )
	;;
		\?)
   	Usage && echo $USAGE
  	exit 1
	;;
	esac
done

# Check inconsistencies & set default stuff
[ ! -z "$IDX_MT0" ] && BOOL_MT0=1 || BOOL_MT0=0
[ ! -z "$IDX_MTs" ] && BOOL_MTs=1 || BOOL_MTs=0
[ ! -z "$IDX_MTd" ] && BOOL_MTd=1 || BOOL_MTd=0
CHECKSUM=$(( $BOOL_MT0+$BOOL_MTs+$BOOL_MTd ))
if [[ $CHECKSUM -eq 3 ]]; then
	FLAG_IDX=1
	IDX_CAT+=( "${IDX_MT0[@]}" "${IDX_MTs[@]}" "${IDX_MTd[@]}" )
	DUPLICATE=$(printf '%s\n' "${IDX_CAT[@]}"|awk '!($0 in seen){seen[$0];next} 1')
	if [[ ! -z $DUPLICATE ]]; then
		echo "-------------------------------------------------------------------------------"
		echo "Inconsistencies in provided -R/-S/-D options: at least one index is duplicated."
		exit
	fi
	if [[ ${#TEMPLATESMASK_PATH[@]} -eq 1 ]]; then
		FLAG_IDX=0 # single template for skull-stripping: providing -R/-S/-D options is useless
	fi
elif [[ $CHECKSUM -eq 1 || $CHECKSUM -eq 2 ]]; then
	echo "---------------------------------------------------------------------------------"
	echo "Inconsistencies in provided -R/-S/-D options: at least one option does not exist."
	exit
fi

if [ ! -z $N_THREADS ] 	; then export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$N_THREADS ; fi
if [ -z $KEEP_TMP ] 	; then KEEP_TMP=0 ; fi

if [[ ! -s ${ANTSPATH}/antsRegistration ]]; then
	echo "------------------------------------------------------------------------------------------"
    echo "antsRegistration program can't be found. Please (re)define \$ANTSPATH in your environment."
    exit
fi

if [[ -z `which bet` && -z $TEMPLATES_PATH ]]; then
	echo "---------------------------------------------------------------------------"
    echo "BET program can't be found. Please (re)define FSL path in your environment."
    exit
elif [[ ! -z `which bet` && -z $TEMPLATES_PATH ]]; then
	BET_FLAG=1
fi
if (( $(echo "$BET_g > 1.0" | bc -l) )) || (( $(echo "$BET_g < -1.0" | bc -l) )) ; then
	echo "--------------------------------------------------------------------------------"
    echo "BET vertical gradient in fractional intensity threshold (-g) should be within [-1;1]."
    exit
fi
if (( $(echo "$BET_f > 1.0" | bc -l) )) || (( $(echo "$BET_f < 0" | bc -l) )) ; then
	echo "----------------------------------------------------------"
    echo "BET fractional intensity threshold (-f) should be within [0;1]."
    exit
fi

if [[ ! -f $INPUT_NIIPATH ]]; then
	echo "----------------"
    echo "Input not found."
    exit
else
	# header information to catch 4th dimension amount
	SIZESTRING=$( ${ANTSPATH}/PrintHeader ${INPUT_NIIPATH} 2 )
	SIZESTRING="${SIZESTRING%\\n}"
	SIZE=( `echo ${SIZESTRING##*x}` )
	IDX=`seq 0 $(($SIZE-1))`
	IDX_SUFF=( `seq -f "10%02g" 0 $(($SIZE-1))` )

	if [[ FLAG_IDX -eq 0 ]]; then # simplest case [MT0, MTs, MTd, ..., MTd]
		IDX_MT0=( 1 ) # first volume indexed as "1"
		IDX_MTs=( $(seq 2 2 $(($SIZE))) )
		IDX_MTd=( $(seq 3 2 $(($SIZE))) )
	fi
fi
IDX_TARGET+=( "${IDX_MTs[@]}" "${IDX_MTd[@]}" )



# Format paths
INPUT_PREF=${INPUT_NIIPATH/%.*} # delete .nii or .nii.gz
INPUT_PREF=${INPUT_PREF##*/}
TMP_PATH=$(dirname `readlink -f ${INPUT_NIIPATH}`)/tmp_MoCo_${INPUT_PREF}/
mkdir -p ${TMP_PATH}

TARGET_NIIPATH=${TMP_PATH}${INPUT_PREF}_N4E_target.nii
SPLIT_PREF=${TMP_PATH}${INPUT_PREF}_splitted_.nii
SPLIT_NIIS=(					${IDX_SUFF[@]/%/.nii} 									)
SPLIT_NIIPATHS=( 				${SPLIT_NIIS[@]/#/${TMP_PATH}${INPUT_PREF}_splitted_} 	)	
SPLIT_WARPED_NIIPATHS=( 		${SPLIT_NIIPATHS[@]/.nii/Warped.nii.gz} 				)
SPLIT_N4_NIIPATHS=( 			${SPLIT_NIIPATHS[@]/.nii/N4.nii.gz} 					)
SPLIT_N4E_NIIPATHS=(			${SPLIT_NIIPATHS[@]/.nii/N4E.nii.gz} 					)
SPLIT_N4E_WARPED_PREFNIIPATHS=( ${SPLIT_NIIPATHS[@]/.nii/N4E_} 							)
SPLIT_N4E_WARPED_MATPATHS=( 	${SPLIT_NIIPATHS[@]/.nii/N4E_0GenericAffine.mat} 		)
SPLIT_N4E_WARPED_NIIPATHS=( 	${SPLIT_NIIPATHS[@]/.nii/N4E_Warped.nii.gz} 			)

## Split 4D input into 3Ds
${ANTSPATH}/ImageMath 4 ${SPLIT_PREF} TimeSeriesDisassemble ${INPUT_NIIPATH}

## N4 + brain extraction over individual native MT0 & MTw
for ii in ${IDX[@]}; do
	${ANTSPATH}/N4BiasFieldCorrection \
				-i ${SPLIT_NIIPATHS[$ii]} \
				-o ${SPLIT_N4_NIIPATHS[$ii]} \
				-d 3 -s 2 -v 1 -c [50x50x50x50,0.0000000001]
				
	if [ $BET_FLAG -eq 1 ]; then 		

		echo "-----------------------------------"
		echo "Skull-stripping performed using BET"	
		bet ${SPLIT_N4_NIIPATHS[$ii]} ${SPLIT_N4E_NIIPATHS[$ii]} -R -f $BET_f -g $BET_g -v

	elif [[ ${#TEMPLATES_PATH[@]} -eq 1 ]]; then

		echo "-------------------------------------------------------------------------------"
		echo "Skull-stripping performed using antsBrainExtraction.sh --- single template case"	
		antsBE_OUTPUT_PREF=${TMP_PATH}/antsBE_splitted_${IDX_SUFF[$ii]}/

		${ANTSPATH}/antsBrainExtraction.sh 	-d 3 \
											-a ${SPLIT_N4_NIIPATHS[$ii]} \
											-e ${TEMPLATES_PATH} \
											-m ${TEMPLATESMASK_PATH} \
											-o ${antsBE_OUTPUT_PREF}
		cp ${antsBE_OUTPUT_PREF}/BrainExtractionBrain.nii.gz ${SPLIT_N4E_NIIPATHS[$ii]} 

	elif [[ ${#TEMPLATES_PATH[@]} -eq 3 ]]; then

		echo "------------------------------------------------------------------------------"
		echo "Skull-stripping performed using antsBrainExtraction.sh --- three template case"	
		antsBE_OUTPUT_PREF=${TMP_PATH}/antsBE_splitted_${IDX_SUFF[$ii]}/
		
		if 		[[ ${IDX_MT0[*]} == *$(( $ii+1 ))*  ]]; then
			TEMPLATES_PATH_TMP=${TEMPLATES_PATH[0]}
			TEMPLATESMASK_PATH_TMP=${TEMPLATESMASK_PATH[0]}
		elif 	[[ ${IDX_MTs[*]} == *$(( $ii+1 ))* ]]; 	then
			TEMPLATES_PATH_TMP=${TEMPLATES_PATH[1]}
			TEMPLATESMASK_PATH_TMP=${TEMPLATESMASK_PATH[1]}
		elif 	[[ ${IDX_MTd[*]} == *$(( $ii+1 ))* ]]; 	then
			TEMPLATES_PATH_TMP=${TEMPLATES_PATH[2]}
			TEMPLATESMASK_PATH_TMP=${TEMPLATESMASK_PATH[2]}
		fi

		${ANTSPATH}/antsBrainExtraction.sh 	-d 3 \
											-a ${SPLIT_N4_NIIPATHS[$ii]} \
											-e ${TEMPLATES_PATH_TMP} \
											-m ${TEMPLATESMASK_PATH_TMP} \
											-o ${antsBE_OUTPUT_PREF}
		cp ${antsBE_OUTPUT_PREF}/BrainExtractionBrain.nii.gz ${SPLIT_N4E_NIIPATHS[$ii]} 

	fi
done

## Rigid registration of ihMTw volumes, cumulate averaging, & create target (WITH appropriate MTw)
SPLIT_N4E_WARPED_TOAVER_NIIPATHS=()
cnt=0
for ii in ${IDX_TARGET[@]}; do
	if [ ${cnt} -eq 0 ]; then
		FIXED_NIIPATH=${SPLIT_N4E_NIIPATHS[$ii-1]}
	else
		${ANTSPATH}/AverageImages 3 ${TARGET_NIIPATH} 0 ${SPLIT_N4E_WARPED_TOAVER_NIIPATHS[@]:0:${cnt}}
		FIXED_NIIPATH=${TARGET_NIIPATH}
	fi
	MOVING_NIIPATH=${SPLIT_N4E_NIIPATHS[$ii-1]}
	OUTPUT_PREFIXNIIPATH=${SPLIT_N4E_WARPED_PREFNIIPATHS[$ii-1]}

	${ANTSPATH}/antsRegistration 	-d 3 \
									-m MI[${FIXED_NIIPATH}, ${MOVING_NIIPATH}, 1, 32, Regular, 0.25]  \
									-o [${OUTPUT_PREFIXNIIPATH}, ${OUTPUT_PREFIXNIIPATH}Warped.nii.gz] \
									-c [500x250x100,1e-6,10] \
									-f 4x2x1 \
									-s 2x1x0vox  \
									-n Linear \
									-w [0.005,0.995] \
									-t Rigid[0.01] \
									-v 1
	SPLIT_N4E_WARPED_TOAVER_NIIPATHS+=( "${OUTPUT_PREFIXNIIPATH}Warped.nii.gz" )
	((cnt++))	
done
${ANTSPATH}/AverageImages 3 ${TARGET_NIIPATH} 0 ${SPLIT_N4E_WARPED_TOAVER_NIIPATHS[@]}

## Register everything onto final target
for ii in ${IDX[@]}; do
	FIXED_NIIPATH=${TARGET_NIIPATH}
	MOVING_NIIPATH=${SPLIT_N4E_NIIPATHS[$ii]}
	OUTPUT_PREFIXNIIPATH=${SPLIT_N4E_WARPED_PREFNIIPATHS[$ii]}
	${ANTSPATH}/antsRegistration 	-d 3 \
									-m MI[${FIXED_NIIPATH}, ${MOVING_NIIPATH}, 1, 32, Regular, 0.25]  \
									-o [${OUTPUT_PREFIXNIIPATH}, ${OUTPUT_PREFIXNIIPATH}Warped.nii.gz] \
									-c [500x250x100,1e-6,10] \
									-f 4x2x1 \
									-s 2x1x0vox \
									-n Linear \
									-w [0.005,0.995] \
									-t Rigid[0.01] \
									-v 1	

	REF_NIIPATH=${TARGET_NIIPATH}
	MOVING_NIIPATH=${SPLIT_NIIPATHS[$ii]}
	WARPED_NIIPATH=${SPLIT_WARPED_NIIPATHS[$ii]}
	TRF_MATPATH=${SPLIT_N4E_WARPED_MATPATHS[$ii]}
	${ANTSPATH}/antsApplyTransforms -d 3 -v 1 \
									-r ${REF_NIIPATH} \
									-i ${MOVING_NIIPATH} \
									-o ${WARPED_NIIPATH} \
									-t ${TRF_MATPATH}
done
${ANTSPATH}/ImageMath 4 ${OUTPUT_NIIPATH} TimeSeriesAssemble 1 0 ${SPLIT_WARPED_NIIPATHS[@]}

echo "---------------"
echo "ihMT-MoCo: done"

## Clean (or not)
if [ ${KEEP_TMP} -eq 0 ]; then
	cleanup
fi