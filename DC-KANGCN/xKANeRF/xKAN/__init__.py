def get_kan_model(kan_basis_type='bspline'):
    if kan_basis_type == 'bspline':
        from xKANeRF.xKAN.bspine_kan import BSpline_KAN
        return BSpline_KAN
    elif kan_basis_type == 'chebyshev':
        from xKANeRF.xKAN.chebyshev_kan import Chebyshev_KAN
        return Chebyshev_KAN
    elif kan_basis_type == 'legendre':
        from xKANeRF.xKAN.legendre_kan import Legendre_kan
        return Legendre_kan
    else:
        print("Not Implemented!!!")