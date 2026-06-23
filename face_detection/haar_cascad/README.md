# Haar cascade for face detection

(intro)

## Haar features and classifier

In order to detect features from faces (shadows under the eyes, contrast of the nose), we use Haar **filters**. 

![alt text](https://jmlb.github.io/images/20180630/img_12a.jpg)

Those filters, applied to a small window in the image, will calculate : $\text{feature value} = \text{sum white zone} - \text{sum black zone}$. 
We see with a *two rectangle*-filter that if $\text{feature value}$ is high, then there is a lot of contrast in the window we selected. It is understandable that **thousands of these filters** will catch characteristics for face detection.

Concretely, we build a classifiers linked to each Haar feature as :

$$h(x) = \begin{cases} 1 & \text{if } p f(x) < p \theta \\ -1 & \text{else} \end{cases}$$

where :
* $f(x)$ : feature value calculated from the image x (and the linked filter).
* $\theta$ : threshold that will minimise the error.
* $p \in \{-1, 1\}$ : polarity ($+1$ if the features from the faces are under the threshold).

Each image gets a **weight $w_i$** to separate the obvious detection ($w_i<<1/N$) from the images where there is a doubt. The error is :

$$\epsilon = \sum_{i=1, h_t(x_i) \neq y_i}^N w_i$$

The factor of importance $\alpha = \frac{1}{2} \ln\left(\frac{1 - \epsilon}{\epsilon}\right)$ is used to update the weights :
$$w_i^{(new)} = w_i \cdot \exp\left(-\alpha_t y_i h(x_i)\right)$$