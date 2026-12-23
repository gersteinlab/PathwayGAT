library(ggplot2)
result <- read.table('files/retune_top_gene_IPA/JHU_PRAD_retune_top50_gene_IPA_pathway.txt', header = T, sep = '\t', quote = '', skip = 2, stringsAsFactors = F)
result <- result[grepl('Cancer', result$Ingenuity.Canonical.Pathways) | grepl('cancer', result$Ingenuity.Canonical.Pathways), ]
result$Ingenuity.Canonical.Pathways <- as.factor(result$Ingenuity.Canonical.Pathways)
result <- result[order(result$X.log.p.value., decreasing = T), ]
ggplot(result) + geom_bar(stat="identity", width=0.6, aes(reorder(Ingenuity.Canonical.Pathways, X.log.p.value.),X.log.p.value.),fill="#2166ac",colour="#1d2a33") + 
  coord_flip() +
  labs(x="Ingenuity Canonical Pathways",y=expression(-log10(Pvalue)), title="IPA pathways") +
  theme_bw() +
  theme(plot.title = element_text(hjust = 0.5))  +
  theme(axis.title.x =element_text(size=24), 
        axis.title.y=element_text(size=24), 
        title=element_text(size=24)) +
  theme(axis.text.y = element_text(size = 20),
        axis.text.x = element_text(size = 20))

result <- read.table('files/retune_top_gene_IPA/JHU_PRAD_retune_top50_gene_IPA_disease.txt', header = T, sep = '\t', quote = '', skip = 2, stringsAsFactors = F)
result <- result[grepl('Prostat', result$Diseases.or.Functions.Annotation) | grepl('prostat', result$Diseases.or.Functions.Annotation), ]
result$Diseases.or.Functions.Annotation <- as.factor(result$Diseases.or.Functions.Annotation)
ggplot(result) + geom_bar(stat="identity", width=0.6, aes(reorder(Diseases.or.Functions.Annotation, p.value, decreasing = T),-log10(p.value)),fill="#b2182b",colour="#1d2a33") + 
  coord_flip() +
  labs(x="Disease Annotation",y=expression(-log10(Pvalue)), title="IPA disease") +
  theme_bw() +
  theme(plot.title = element_text(hjust = 0.5))  +
  theme(axis.title.x =element_text(size=24), 
        axis.title.y=element_text(size=24), 
        title=element_text(size=24)) +
  theme(axis.text.y = element_text(size = 20),
        axis.text.x = element_text(size = 20))
