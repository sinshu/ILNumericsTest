using System;
using NumFlat;
using ILNumerics.F2NET;

public static class Program
{
    public static unsafe void Main(string[] args)
    {
        var lapack = new ManagedLAPACK();

        Mat<double> a =
        [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
        ];

        var s = new Vec<double>(Math.Min(a.RowCount, a.ColCount));
        var u = new Mat<double>(a.RowCount, a.RowCount);
        var vt = new Mat<double>(a.ColCount, a.ColCount);
        var info = 0;

        fixed (double* pa = a.Memory.Span)
        fixed (double* ps = s.Memory.Span)
        fixed (double* pu = u.Memory.Span)
        fixed (double* pvt = vt.Memory.Span)
        {
            lapack.dgesvd(
                'A',
                a.RowCount, a.ColCount,
                pa, a.Stride,
                ps,
                pu, u.Stride,
                pvt, vt.Stride,
                ref info);
        }

        Console.WriteLine(u * s.ToDiagonalMatrix() * vt);
    }
}
