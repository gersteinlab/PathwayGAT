library(tidyr)
library(gplots)
library(pheatmap)
library(RColorBrewer)

df_association <- read.table('../result/JHU_PRAD_explanation_association_sample.sorted.txt', 
                             header = T, sep = '\t', quote = '', stringsAsFactors = F)
df_gene_list <- read.table('../result/top_gene_list/JHU_PRAD_top50_gene_names.txt', sep = '\t', header = F, stringsAsFactors = F)
gene_list <- df_gene_list$V1[1:50]
PRAD_microbe_list <- c('Campylobacter.jejuni', 'Neisseria.gonorrhoeae', 'Klebsiella.pneumoniae', 'Enterococcus.faecalis', 'Cutibacterium.acnes', 'Pseudomonas.aeruginosa', 'Listeria.monocytogenes', 'Lactiplantibacillus.plantarum', 'Lacticaseibacillus.rhamnosus', 'Salmonella.enterica', 'Escherichia.coli', 'Helicobacter.pylori'),
other_microbe_list <- c('Clostridium.botulinum', 'Enterococcus.faecium', 'Plantactinospora.sp..BC1', 'Bacillus.velezensis', 'Escherichia.albertii', 'Staphylococcus.aureus', 'Phocaeicola.dorei', 'Acinetobacter.baumannii', 'Bacillus.anthracis', 'Streptococcus.infantis'),
microbe_list <- c(PRAD_microbe_list, other_microbe_list)
df_association_select <- df_association[which(df_association$microbe %in% microbe_list), ]
df_association_select <- df_association_select[which(df_association_select$gene %in% gene_list), c('gene', 'microbe', 'pearson')]
df_association_select <- df_association_select %>% pivot_wider(names_from = microbe, values_from = pearson)
df_association_matrix <- as.matrix(df_association_select[, 2:ncol(df_association_select)])
row.names(df_association_matrix) <- df_association_select$gene
df_association_matrix <- t(df_association_matrix)

pheatmap(df_association_matrix,
         show_rownames=T, show_colnames=T, cluster_cols=T, cluster_rows=T, 
         scale = "none", color = colorRampPalette(c("#2166ac", "#f7f7f7", "#b2182b"))(1000), # Change color here
         border = FALSE, fontsize = 20,
         filename = '../plot/JHU_final/gene_microbe_explanation_association_heatmap/JHU_PRAD_cancer_gene_cancer_microbe_sample_association_none.pdf', height = 8, width = 16)