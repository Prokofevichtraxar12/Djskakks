"""Scenario inputs, not measured performance. SI except minutes and Wh."""
from math import isclose


def power(kmh, drag_area, efficiency=.65, avionics=20):
    return .5 * 1.225 * drag_area * (kmh / 3.6)**3 / efficiency + avionics


def capacity(fast_w, cruise_w, fast_minutes, total=20, reserve=.2):
    assert 0 <= fast_minutes <= total and 0 <= reserve < 1
    return (fast_w*fast_minutes + cruise_w*(total-fast_minutes)) / (60*(1-reserve))


if __name__ == "__main__":
    assert isclose(capacity(240, 120, 10), 75)
    assert isclose(power(310, .01)-20, 8*(power(155, .01)-20))
    print("model CdA eta fast_W mixed_Wh continuous_Wh")
    for name, area, cruise in [("X", .010, 450), ("Wing", .005, 160)]:
        for factor, eta in [(.8, .75), (1, .65), (1.2, .55)]:
            fast = power(310, area*factor, eta)
            print(name, f"{area*factor:.3f}", eta, round(fast),
                  round(capacity(fast, cruise, 1)), round(capacity(fast, cruise, 20)))
