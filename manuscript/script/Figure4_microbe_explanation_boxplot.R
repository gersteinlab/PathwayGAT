library(ggplot2)
library(RColorBrewer)

df_microbe_PRAD <- read.table('JHU_PRAD_microbe_q75m2_gene_q75m2_sampleType_explanation_microbe.txt', header = T, sep = '\t', quote = '', stringsAsFactors = F)
df_microbe_taxonomy <- read.table('../data/taxdump/rankedlineage.txt', sep = '\t', header = T, quote = '', comment.char = '', stringsAsFactors = F)

microbe_sum_PRAD <- as.data.frame(sort(colSums(df_microbe_PRAD[, 2:ncol(df_microbe_PRAD)]), decreasing = T))
colnames(microbe_sum_PRAD) <- c('value')
df_microbe_sum_PRAD <- data.frame(microbe = row.names(microbe_sum_PRAD), value = microbe_sum_PRAD$value, index = 1:nrow(microbe_sum_PRAD))

df_microbe_taxonomy_PRAD <- df_microbe_taxonomy[which(df_microbe_taxonomy$tax_id %in% PRAD_microbe_list), ]
df_microbe_taxonomy_PRAD$tax_name <- factor(df_microbe_taxonomy_PRAD$tax_name, levels = df_microbe_taxonomy_PRAD$tax_name)

df_microbe_class_PRAD <- df_microbe_taxonomy_PRAD[, c('tax_name', 'class')]
colnames(df_microbe_class_PRAD) <- c('microbe', 'class')
df_microbe_class_PRAD$microbe <- gsub(' ', '.', df_microbe_class_PRAD$microbe)
df_microbe_sum_tax_PRAD <- merge(df_microbe_sum_PRAD, df_microbe_class_PRAD, by = 'microbe', all.x = T)
df_microbe_sum_tax_PRAD$class[is.na(df_microbe_sum_tax_PRAD$class)] <- 'other'
df_microbe_sum_tax_PRAD$class <- factor(df_microbe_sum_tax_PRAD$class, levels = c('Actinomycetes', 'Bacilli', 'Bacteroidia', 'Betaproteobacteria', 'Clostridia', 'Epsilonproteobacteria', 'Gammaproteobacteria', 'other'))

a <- ggplot() + 
    geom_boxplot(data = df_microbe_sum_tax_PRAD, mapping = aes(x = class, y = value)) + 
    geom_point(data = df_microbe_sum_tax_PRAD[which(df_microbe_sum_tax_PRAD$class != 'other'), ], mapping = aes(x = class, y = value, color = class), size = 3) + 
    scale_color_manual(values = c(colorRampPalette(brewer.pal(8, 'Set1'))(7), 'grey80')) + 
    scale_y_continuous(expand = c(0, 0)) +
    coord_cartesian(ylim = c(0, 40000)) + 
    xlab('microbe class') + 
    ylab('explanation value') + 
    theme_classic() + 
    theme(text = element_text(size = 15), axis.text.x = element_text(angle = 315, hjust = 0), legend.position = 'none')
ggsave(file.path(plot_dir, paste0(PRAD_prefix, '_microbe_class_relative_percent_boxplot.pdf')), a, width = 9, height = 7.5)
