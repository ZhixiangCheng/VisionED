import torch
from torch import nn
from model.model_utils import weights_init
from model.model_utils import get_classifier



# Chemical classifier: predicting their chemical information (EGP)
class ChemicalClassifier(nn.Module):
    def __init__(self, in_features, num_tasks):
        super(ChemicalClassifier, self).__init__()
        self.chemicalClassifier = get_classifier(arch="arch1", in_features=in_features, num_tasks=num_tasks)
        self.apply(weights_init)

    def forward(self, x):
        logit = self.chemicalClassifier(x)
        return logit


# Cluster classifier: predicting their cluster label (QCP)
class ClusterClassifier(nn.Module):
    def __init__(self, in_features, num_tasks):
        super(ClusterClassifier, self).__init__()
        self.clusterClassifier = get_classifier(arch="arch1", in_features=in_features, num_tasks=num_tasks)
        self.apply(weights_init)

    def forward(self, x):
        logit = self.clusterClassifier(x)
        return logit


# CAP
# MaxType classifier: predicting their max charge atom type
class MaxTypeClassifier(nn.Module):
    def __init__(self, in_features, num_tasks):
        super(MaxTypeClassifier, self).__init__()
        self.maxTypeClassifier = get_classifier(arch="arch1", in_features=in_features, num_tasks=num_tasks)
        self.apply(weights_init)

    def forward(self, x):
        logit = self.maxTypeClassifier(x)
        return logit

# MinType classifier: predicting their min charge atom type
class MinTypeClassifier(nn.Module):
    def __init__(self, in_features, num_tasks):
        super(MinTypeClassifier, self).__init__()
        self.minTypeClassifier = get_classifier(arch="arch1", in_features=in_features, num_tasks=num_tasks)
        self.apply(weights_init)

    def forward(self, x):
        logit = self.minTypeClassifier(x)
        return logit


# MaxMinValue classifier: predicting their max and min charge value
class MaxMinValueClassifier(nn.Module):
    def __init__(self, in_features, num_tasks):
        super(MaxMinValueClassifier, self).__init__()
        self.maxminvalueClassifier = get_classifier(arch="arch1", in_features=in_features, num_tasks=num_tasks)
        self.apply(weights_init)

    def forward(self, x):
        logit = self.maxminvalueClassifier(x)
        return logit


class FinetuneClassifier(nn.Module):
    def __init__(self, in_features, num_tasks, arch):
        super(FinetuneClassifier, self).__init__()
        self.finetuneClassifier = get_classifier(arch=arch, in_features=in_features, num_tasks=num_tasks)
        self.apply(weights_init)

    def forward(self, x):
        logit = self.finetuneClassifier(x)
        return logit
