library(gplots)
library(pheatmap)

df_gene <- read.table('JHU_PRAD_microbe_q75m2_gene_q75m2_sampleType_explanation_gene.txt', header = T, sep = '\t', quote = '', stringsAsFactors = F)
df_pathway <- read.table('JHU_PRAD_microbe_q75m2_gene_q75m2_sampleType_explanation_pathway_feature.txt', header = T, sep = '\t', quote = '', stringsAsFactors = F)
df_microbe <- read.table('JHU_PRAD_microbe_q75m2_gene_q75m2_sampleType_explanation_microbe.txt', header = T, sep = '\t', quote = '', stringsAsFactors = F)
df_pathway_gene <- read.table('../data/wikipath2021.tsv', header = F, sep = '\t', quote = '', stringsAsFactors = F)
df_pathway_microbe <- read.table('../data/wikipath_JHU_PRAD_microbe.txt', header = F, sep = '\t', quote = '', stringsAsFactors = F)

list_gene_length <- c()
list_microbe_length <- c()

for (i in 1:nrow(df_pathway_gene)) {
    list_genes <- unlist(strsplit(df_pathway_gene[i, 2], ','))
    list_gene_length <- append(list_gene_length, length(list_genes))
    list_microbes <- unlist(strsplit(df_pathway_microbe[i, 2], ','))
    list_microbe_length <- append(list_microbe_length, length(list_microbes))
}

pathway_gene_sum <- as.data.frame(rowSums(df_pathway[, 2:6969]) / list_gene_length, decreasing = T)
colnames(pathway_gene_sum) <- c('value')
df_pathway_gene_sum <- data.frame(pathway = df_pathway$pathway, index = pathway_gene_sum$value)
df_pathway_gene_sum <- df_pathway_gene_sum[order(df_pathway_gene_sum$index, decreasing = T), ]
#df_pathway_gene_sum$pathway <- stringr::str_wrap(gsub('\\.', ' ', df_pathway_gene_sum$pathway), width = 60, whitespace_only = F)
pathway_microbe_sum <- as.data.frame(rowSums(df_pathway[, 6970:ncol(df_pathway)]) / list_microbe_length, decreasing = T)
colnames(pathway_microbe_sum) <- c('value')
df_pathway_microbe_sum <- data.frame(pathway = df_pathway$pathway, index = pathway_microbe_sum$value)
df_pathway_microbe_sum <- df_pathway_microbe_sum[order(df_pathway_microbe_sum$index, decreasing = T), ]
#df_pathway_microbe_sum$pathway <- stringr::str_wrap(gsub('\\.', ' ', df_pathway_microbe_sum$pathway), width = 60, whitespace_only = F)

gene_sum <- as.data.frame(sort(colSums(df_gene[, 2:ncol(df_gene)]), decreasing = T))
colnames(gene_sum) <- c('value')
df_gene_sum <- data.frame(gene = row.names(gene_sum), value = gene_sum$value, index = 1:nrow(gene_sum))
microbe_sum <- as.data.frame(sort(colSums(df_microbe[, 2:ncol(df_microbe)]), decreasing = T))
colnames(microbe_sum) <- c('value')
df_microbe_sum <- data.frame(microbe = row.names(microbe_sum), value = microbe_sum$value, index = 1:nrow(microbe_sum))

df_pathway_matrix <- as.matrix(df_pathway[, 2:ncol(df_pathway)])
colnames(df_pathway_matrix) <- colnames(df_pathway)[2:ncol(df_pathway)]
row.names(df_pathway_matrix) <- df_pathway$pathway

pathway_gene_list <- df_pathway_gene_sum$pathway[1:20]
gene_list <- df_gene_sum$gene[1:50]

df_plot <- df_pathway_matrix[pathway_gene_list, gene_list]
df_plot <- df_plot[rowSums(df_plot) != 0, ]

df_gene_anno <- read.table('../data/NCG_cancerdrivers_annotation_supporting_evidence.tsv', sep = '\t', quote = '', header = T, stringsAsFactors = F)
PRAD_gene_list <- unique(df_gene_anno$symbol[df_gene_anno$primary_site %in% c('prostate', 'multiple')])
other_gene_list <- unique(df_gene_anno$symbol[-which(df_gene_anno$primary_site %in% c('prostate', 'multiple'))])
other_gene_list <- other_gene_list[-which(other_gene_list %in% PRAD_gene_list)]

annotation_col <- data.frame(cancer = ifelse(colnames(df_plot) %in% PRAD_gene_list, 'PRAD gene', ifelse(colnames(df_plot) %in% other_gene_list, 'other cancer gene', 'non-cancer gene')))
row.names(annotation_col) <- colnames(df_plot)
ann_colors = list(cancer = c('PRAD gene' = 'tomato1', 'other cancer gene' = 'green1', 'non-cancer gene' = 'grey80'))

pheatmap(
    df_plot,
    show_rownames = TRUE,
    show_colnames = TRUE,
    cluster_cols = TRUE,
    cluster_rows = FALSE,
    scale = 'none',
    color = colorRampPalette(c("#ffffcc", "#fd8d3c", "#800026"))(1000), # Change color here
    border_color = NA,
    fontsize = 18,
    annotation_col = annotation_col,
    annotation_colors = ann_colors,
    filename = '../plot/JHU_final/pathway_gene_heatmap/JHU_PRAD_pathway_gene_heatmap.pdf',
    height = 15,
    width = 35
)

