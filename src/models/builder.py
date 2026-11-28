# -*- coding: utf-8 -*-

"""Example code for the Builder Module. This code is meant
just for illustrating basic anomaly detection models

Update this when you start working on your own Anomaly Detection project.
"""

import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------#
#                                 MODULE                                   #
# ------------------------------------------------------------------------------#

#NB inserted imports into branches of build() to enable lazy imports

# ------------------------------------------------------------------------------#
#                                 Config                                    #
# ------------------------------------------------------------------------------#


# ------------------------------------------------------------------------------#
#                                MODEL BUILDER                                  #
# ------------------------------------------------------------------------------#

class BenchmarkBuilder(object):
    """
    Class represents that a builder to build dummy classification model
    """

    @staticmethod
    def build(model_name, config, **kwargs):
        """
        Build a XLMR multi-modal late concat model.

        Arguments:
        ---------
            model_name: model to build

        Returns
        -------
            model: benchmark model
                

        """

        if model_name == 'ssad':
            from .ssad import SSAD
            model = SSAD(config)
        elif model_name == "supervised":
            from .supervised import XGB
            seed = kwargs.get('seed')
            model = XGB(config, seed=seed)
        elif model_name == 'deepSAD':
            from .DeepSAD import DeepSAD
            seed = kwargs.get('seed')
            dataset_name = kwargs.get('dataset_name')
            model_name = dataset_name + "_mlp"

            model = DeepSAD(config)
            model.set_network(model_name)

        elif model_name == 'unsupervised':
            from .unsupervised import UnsupervisedModel
            seed = kwargs.get('seed')
            model = UnsupervisedModel(config, seed=seed)
        elif model_name == 'devnet':
            from .devnet import DevNet
            seed = kwargs.get('seed')
            model = DevNet(config, seed=seed)
        elif model_name == 'vime':
            from .vime import VIME
            model = VIME(config)
        elif model_name == "dads":
            from .dads import DADS
            model = DADS(config, kwargs.get('dataset_name'))
        elif model_name == "dplan":
            from .dplan import dplan
            model = dplan(config)
        elif model_name == "static_stoc":
            from .stoc import StaticSTOC
            seed = kwargs.get('seed')
            dataset_name = kwargs.get('dataset_name')
            model = StaticSTOC(config, seed=seed, dataset=dataset_name)
        elif model_name == "dynamic_stoc":
            from .stoc import DynamicSTOC
            seed = kwargs.get('seed')
            dataset_name = kwargs.get('dataset_name')
            model = DynamicSTOC(config, seed=seed, dataset=dataset_name)
        elif model_name == "latentoe":
            from .latentoe import LatentOE
            model = LatentOE(config)
        else:
            assert 0

        return model
