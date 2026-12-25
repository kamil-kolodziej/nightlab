"""Mean-luma limits shared by the judges that must agree on what is far too dark or bright."""

#: A picture with a lower mean luma (0-255) is far too dark: the default (`"low"`) limit of the
#: `exposure` judge, which rejects it. `blur` does not judge the sharpness of such a picture.
MIN_MEAN_LUMA = 8.0
#: A picture with a higher mean luma is far too bright (same default limit).
MAX_MEAN_LUMA = 247.0
