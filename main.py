import os,sys,argparse
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from my_torch import NN_mdp



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process input and output files.")
    parser.add_argument("input_file", help="Path to the input file")
    parser.add_argument("output_file", help="Name of the output file")
    args = parser.parse_args()

    input_file = args.input_file
    output_file = args.output_file

    #print(f"Input: {input_file}")
    #print(f"Output: {output_file}")
    try:
        inputdata = pd.read_csv(args.input_file, sep="\t",header=0)
        print(f"Data read successfully: {args.input_file}")
    except Exception as e:
        print(f"Failed to read data: {e}")
        sys.exit(1)
    if inputdata.shape[1] < 2:
        print("There is no enough columns.")
        sys.exit(1)
    inputdata.columns = ["dis", "gene"] + list(inputdata.columns[2:])
    inputdata.dropna(subset=["dis", "gene"], inplace=True)
    inputdata["geneid_str"] = inputdata["gene"].astype(str)
    if inputdata.empty:
        print("There is no enough rows.")
        sys.exit(1)
    pre_bl_mi_me_ag=pd.read_csv(".\data\pre_bl_mi_me_ag1.txt",sep="\t",header=0)
    pre_bl_hu_re_gene=pd.read_csv(".\data\pre_bl_hu_re_gene1.txt",sep="\t",header=0)
    pre_bl_api_me_re_hu_jm=pd.read_csv(".\data\pre_bl_api_me_re_hu_jm1.txt",sep="\t",header=0)
    model = NN_mdp()
    model.load_state_dict(torch.load(".\\data\\mdp_net_new5_3474_state_dict.pth", map_location='cpu'))
    model.eval()
    pre_bl_hu_re_gene["geneid1_str"] = pre_bl_hu_re_gene["geneid1"].astype(str)
    pre_microbes=pd.read_csv(r".\data\pre_microbes.txt",sep="\t",header=0)
    pre_meta=pd.read_csv(r".\data\pre_meta.txt",sep="\t",header=0)
    pre_genes=pd.read_csv(r".\data\pre_genes.txt",sep="\t",header=0)
    pre_reaction=pd.read_csv(r".\data\pre_reaction.txt",sep="\t",header=0)
    pre_meta.index=list(pre_meta["meta"])
    pre_meta["num"]=0
    pre_reaction.index=list(pre_reaction["reaction"])
    pre_reaction["num"]=0
    pre_microbes.index=list(pre_microbes["microbe"])
    pre_microbes["num"]=0
    pre_genes["genes_str"] = pre_genes["genes"].astype(str)
    pre_genes.index = pre_genes["genes_str"]
    pre_genes["num"] = 0
    title2 = "\t".join(list(pre_meta["meta"]) + list(pre_reaction["reaction"]) + list(pre_genes["genes_str"]))
    action_df = pd.DataFrame(columns=title2.strip().split("\t"))
    action_df_label = pd.DataFrame(columns=["microbe", "disease"])
    vmh_rec_info = pd.read_csv(".\\data\\vmh_tax_all_rk_use_UI.txt", sep="\t", header=0)
    vmh_rec_info.columns = ["Taxid","Rec", "GenusX","FatherID","Rank","Genus","Species"]
    meta_api=pd.read_csv(".\\data\\metabolites_UI.txt", sep="\t", header=0)
    reac_api=pd.read_csv(".\\data\\reactions_UI.txt", sep="\t", header=0)    
    input_disease = list(set(inputdata["dis"]))
    for i in range(pre_microbes.shape[0]):
        microbe_i = pre_microbes["microbe"].iloc[i]
        for disease_i in input_disease:
            pre_meta["num"] = 0
            pre_reaction["num"] = 0
            pre_genes["num"] = 0
            pre_bl_mi_me_ag_i = pre_bl_mi_me_ag[pre_bl_mi_me_ag["microbe"] == microbe_i]
            pre_bl_gen_dis_i = inputdata[inputdata["dis"] == disease_i]
            meRE = pd.merge(pre_bl_mi_me_ag_i, pre_bl_api_me_re_hu_jm, how="inner", left_on="abbreviation_r", right_on="meta")
            aRE = pd.merge(meRE, pre_bl_hu_re_gene, how="inner", left_on="reaction", right_on="reactionID")
            aGE = pd.merge(aRE, pre_bl_gen_dis_i, how="inner", left_on="geneid1_str", right_on="geneid_str")
            print((i+1)/pre_microbes.shape[0])
            if aGE.empty:
                continue
            for me in set(aGE["meta"]):
                pre_meta.at[me, "num"] = 1
            for re in set(aGE["reaction"]):
                pre_reaction.at[re, "num"] = 1
            for ge in set(aGE["geneid_str"]):
                pre_genes.at[ge, "num"] = 1
            append_row = list(pre_meta["num"]) + list(pre_reaction["num"]) + list(pre_genes["num"])
            action_df.loc[len(action_df)] = append_row
            action_df_label.loc[len(action_df_label)] = [microbe_i, disease_i]
    if action_df.empty:
        print("Cause limited genes, no data produced for prediction.")
        sys.exit(1)
    mydata_tensor = torch.tensor(action_df.values, dtype=torch.float)
    output = model(mydata_tensor).squeeze()
    action_df_label["pro"] = output.tolist()
    action_df_label=pd.merge(action_df_label,vmh_rec_info,how="left",left_on="microbe",right_on="Rec")
    action_df_label=action_df_label[["microbe","disease","pro","Taxid","Rank","Species","Genus","FatherID"]]
    action_df_label=action_df_label.sort_values(by="pro", ascending=False)
    try:
        action_df_label.to_csv(args.output_file, sep="\t", index=False)
        print(f"Result has been saved to: {args.output_file}")
    except Exception as e:
        print(f"Save failed: {e}")
    print("End")





