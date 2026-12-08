Doing a research for photocard fake or real and the news in it are fake or real, to verify this.

what we have:
for now only dataset\classification-detection-dataset-v1. which actually has two part or two approach.

1: classsification dataset: classifies image if it is even a news photocard or not. metadata.csv holds: image_id,split,is_fake
2: object detection dataset: where it crops out different part of the photocard.
    train: train/images
    val: val/images
    test: test/images

    nc: 11
    names: ['source', 'source_logo', 'image', 'title', 'text', 'date', 'url', 'ad', 'photocard', 'qr_code', 'speaker']



Our approach (A):
A1:: A user side edge gate that filters out images that are not new photocards. mainly to prevent server side load while maintaining privacy. must be used while user face little to none issues or cpu-memry load. dataset 1 to be used
A2: A server side server gate that confirms that the images is really a new photocard. this can be a powerfull model, but efficiency is definietly a target. dataset 1 to be used.
A3: An object detection model that finds out different part of it. dataset 2 to be used here. and the crop out the different parts and ocr the data to extract texts in it. main focus in english and bengali and store all the cropped out image with ocr data. efficient and low resource hungy but fast model is requried.
A4: now the system actually splits into 2 parellal process.
    A4i: using the different detected and cropped out data to be used to train and then test and use to verdict if the image looks real or fake photocard. rather using conventional approach we may use all the data we have, full iamge, cropped out image and ocr data if needed as well. someone suggested me to use MLP to focus on features and the whole iamge and trying to detect the accuracy. if it is feasible we may opt for it or you may suggest a different one. so it says looking fake or real
    A4ii: using ocr data we may find different possible combination of phrases with which we will search through different search engine to find relavent information url link and then fetch those. also we can use other forms of data searching in addition. then we verify the data in image with data fetched.
    in this process we will use an slm. possibly under 3b parameter.
A5. finally verdict: real photocard real news, fake photocard real news, real photocard fake news, fake photocard fake news, uncertain.
    uncertain is achieved when not enough data is available to conclude into a single verdict.

The project will completed in phases.

PHASE 1: building train and test for A1 and A2 both. since we will try to maximize efficiency so we might needed to train and test multiple model. so code should written in the format of test, train, compare and save multiple models. training report and history must be shown and also visualize extensively.
also finally we have to choose and show only the best model, which might be choosen manually.

PHASE 2: building train and test for A3. previously i used rtdetr, you may add some more models as well to compare. training report and history must be shown and also visualize extensively.
also finally we have to choose and show only the best model, which might be choosen manually.

PHASE 3: Develop A4i, you may use multiple suited model to achive the purpose. though i previously used classification models, but you may choose others along with this as well. training report and history must be shown and also visualize extensively.
also finally we have to choose and show only the best model, which might be choosen manually.

PHASE 4: Develop A4ii workflow and all. there can be multiple models are flows to find out to choose best among all. this part is critical so have to be concise.

PHASE 5: finally sum up the whole flow and build a one single workflow out of best choosen flows or models from previous phases. i will be informing these later after completing till phase 4.

important instruction for writting code:
from phase 1 to 4 each phase will have a separete notebook.
but since modifying notebook is inconvinient for claude we may at first build a skeletal notebook and make the code modular. you may work with .py files most of the times for ease.
create a dedicated file structure, a seperate folder for each phases, models and output results also can have some shared resources. dont forget to git commit after each successful update.

since i will use kaggle t4x2 gpu and be using git for version control for this whole. so you may create additional files such as claude.md, readme.md and other that are necessary.
we will do the whole in phase by phase.

finally, each and everything including statistic must be stored in a separete folder to write a complete comprehensive well detailed research journal paper.