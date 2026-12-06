"""Likelihood backends: classes with the shape of gunflows.likelihood_sampler.base.LikelihoodSamplerProtocol, chosen in a
configuration by their dotted path (`sampler_target`). `gunflows.backends.toy.ToyLLH` needs nothing beyond gunflows;
`gunflows.backends.gundam.LikelihoodSampler` imports GUNDAM and ROOT, only when it is used."""
