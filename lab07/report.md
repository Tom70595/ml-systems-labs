Summary Table (Organized by Ch. 9 Efficiency Pillars)
Efficiency Pillar	Model / Technique	Accuracy	Model Size	CPU Latency	Compute / Energy Trade-off Analysis
Baseline (Data/Model)	Oversized Teacher	91.31%	688k params	0.832 ms	High compute cost. Slow to train (65s/epoch). Consumes the most memory and energy.
Model (Pruning)	90% Sparse	91.58%	688k params	1.595 ms	Storage is reduced, but latency worsens. Dense CPU kernels do not skip zeros, so real compute/energy is not saved.
Model (Distillation)	Plain Student	90.24%	131k params	~0.38 ms	Excellent. 80% reduction in size and compute compared to the teacher.
Model (Distillation)	Distilled Student	89.98%	131k params	~0.38 ms	Soft labels provided no benefit because the plain student was already close to the teacher's ceiling.
Conclusion
This lab demonstrates the practical trade-offs between different model compression techniques for edge deployment.

While unstructured magnitude pruning successfully reduced the theoretical model size and maintained high accuracy (up to 90% sparsity), it actually increased CPU inference latency (from 0.832 ms to 1.595 ms). This highlights a critical systems-level lesson: removing individual weights (setting them to zero) does not translate to hardware speedups on dense CPU kernels. Unless specialized hardware or sparse matrix libraries are used, the CPU will still execute the math for the zeroed weights, wasting energy and time.

Conversely, Knowledge Distillation and architectural downsizing achieved massive real-world efficiency gains. By shrinking the model from 688k parameters to 131k parameters, inference latency was reduced by more than half (from 0.832 ms to ~0.38 ms) while maintaining ~90% accuracy. Interestingly, the distilled student (89.98%) slightly underperformed the plain student (90.24%). This happened because the 131k student was already approaching the performance ceiling of the 688k teacher (91.31%), meaning the "soft labels" provided by distillation did not offer significant new knowledge.

Final Recommendation: For resource-constrained edge devices, choosing a smaller, efficient architecture from the start (or using distillation) is vastly superior to deploying a dense, oversized model and trying to prune it post-training.

