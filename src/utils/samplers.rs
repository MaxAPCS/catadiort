use ultraviolet::Vec2;

use crate::utils::hashing::*;

trait Sampler: Sync + Send {
    fn pixel(x: u32, y: u32, n: u32, spp: u16, seed: u64) -> Self
    where
        Self: Sized;
    fn next1(&mut self) -> f32;
    fn next2(&mut self) -> Vec2;
    #[allow(unused)]
    fn skip(&mut self, n: u64);
}

pub enum AnySampler {
    Center(Center),
    Independent(Independent),
    Stratified(Stratified),
    Halton(Halton),
    Sobol(Sobol),
}
impl AnySampler {
    #[inline]
    pub fn pixel(
        x: u32,
        y: u32,
        n: u32,
        spp: u16,
        seed: u64,
        sampler: crate::options::Sampler,
    ) -> Self {
        match sampler {
            crate::options::Sampler::Center => Self::Center(Center::pixel(x, y, n, spp, seed)),
            crate::options::Sampler::Independent => {
                Self::Independent(Independent::pixel(x, y, n, spp, seed))
            }
            crate::options::Sampler::Stratified => {
                Self::Stratified(Stratified::pixel(x, y, n, spp, seed))
            }
            crate::options::Sampler::Halton => Self::Halton(Halton::pixel(x, y, n, spp, seed)),
            crate::options::Sampler::Sobol => Self::Sobol(Sobol::pixel(x, y, n, spp, seed)),
        }
    }

    #[inline]
    pub fn next1(&mut self) -> f32 {
        match self {
            Self::Center(inner) => inner.next1(),
            Self::Independent(inner) => inner.next1(),
            Self::Stratified(inner) => inner.next1(),
            Self::Halton(inner) => inner.next1(),
            Self::Sobol(inner) => inner.next1(),
        }
    }

    #[inline]
    pub fn next2(&mut self) -> Vec2 {
        match self {
            Self::Center(inner) => inner.next2(),
            Self::Independent(inner) => inner.next2(),
            Self::Stratified(inner) => inner.next2(),
            Self::Halton(inner) => inner.next2(),
            Self::Sobol(inner) => inner.next2(),
        }
    }

    // #[inline]
    // pub fn skip(&mut self, n: u64) {
    //     match self {
    //         Self::Center(inner) => inner.skip(n),
    //         Self::Independent(inner) => inner.skip(n),
    //         Self::Stratified(inner) => inner.skip(n),
    //         Self::Halton(inner) => inner.skip(n),
    //         Self::Sobol(inner) => inner.skip(n),
    //     }
    // }
}
impl Default for AnySampler {
    fn default() -> Self {
        Self::Center(Center)
    }
}

#[derive(Clone, Copy)]
pub struct Center;
impl Sampler for Center {
    #[inline]
    fn pixel(_x: u32, _y: u32, _n: u32, _spp: u16, _seed: u64) -> Self
    where
        Self: Sized,
    {
        Self
    }

    #[inline]
    fn next1(&mut self) -> f32 {
        0.5
    }

    #[inline]
    fn next2(&mut self) -> Vec2 {
        Vec2::broadcast(0.5)
    }

    #[inline]
    fn skip(&mut self, _n: u64) {}
}

pub struct Independent {
    rng: Pcg32,
    seed: u64,
}
impl Sampler for Independent {
    fn pixel(x: u32, y: u32, n: u32, _spp: u16, seed: u64) -> Self
    where
        Self: Sized,
    {
        let mut nself = Self {
            rng: Pcg32::new(),
            seed,
        };
        nself
            .rng
            .set_sequence(hash3(x as _, y as _, nself.seed), nself.seed);
        nself.rng.advance((n as u64).wrapping_mul(65536));
        nself
    }

    #[inline]
    fn next1(&mut self) -> f32 {
        self.rng.uniform()
    }

    #[inline]
    fn next2(&mut self) -> Vec2 {
        Vec2::new(self.rng.uniform(), self.rng.uniform())
    }

    #[inline]
    fn skip(&mut self, n: u64) {
        self.rng.advance(n);
    }
}

pub struct Stratified {
    rng: Pcg32,
    seed: u64,

    strata: (u16, u16),
    index: u32,
    hash: u64,
    dimension: i32,
}
impl Sampler for Stratified {
    fn pixel(x: u32, y: u32, n: u32, spp: u16, seed: u64) -> Self
    where
        Self: Sized,
    {
        let factor = super::factor(spp);
        let mut nself = Self {
            rng: Pcg32::new(),
            seed,

            strata: (factor, (spp / factor)),
            index: n,
            hash: hash3(x as _, y as _, seed),
            dimension: 0,
        };
        nself.rng.set_sequence(nself.hash, nself.seed);
        nself.rng.advance((n as u64).wrapping_mul(65536));
        nself
    }

    #[inline]
    fn next1(&mut self) -> f32 {
        let key = low32(hash_dimension(self.hash, self.dimension));
        let p = permutation_element(self.index, self.spp(), key) as f32;
        self.dimension += 1;
        ((self.rng.uniform() + p) / (self.spp() as f32)).min(ONE_MINUS_EPSILON)
    }

    #[inline]
    fn next2(&mut self) -> Vec2 {
        let key = low32(hash_dimension(self.hash, self.dimension));
        let p = permutation_element(self.index, self.spp(), key);
        self.dimension += 2;
        Vec2::new(
            ((p % self.strata.0 as u32) as f32 + self.rng.uniform()) / self.strata.0 as f32,
            ((p / self.strata.0 as u32) as f32 + self.rng.uniform()) / self.strata.1 as f32,
        )
        .min_by_component(Vec2::broadcast(ONE_MINUS_EPSILON))
    }

    #[inline]
    fn skip(&mut self, n: u64) {
        self.dimension += n as i32;
        self.rng.advance(n);
    }
}
impl Stratified {
    #[inline]
    const fn spp(&self) -> u32 {
        self.strata.0 as u32 * self.strata.1 as u32
    }
}

pub struct Halton {
    index: u32,
    hash: u64,
    dimension: i32,
}
impl Sampler for Halton {
    fn pixel(x: u32, y: u32, n: u32, _spp: u16, seed: u64) -> Self
    where
        Self: Sized,
    {
        Self {
            index: n,
            hash: hash3(x as _, y as _, seed),
            dimension: 0,
        }
    }

    #[inline]
    fn next1(&mut self) -> f32 {
        let dim = self.dim();
        self.dimension += 1;
        dim
    }

    #[inline]
    fn next2(&mut self) -> Vec2 {
        Vec2::new(self.next1(), self.next1())
    }

    #[inline]
    fn skip(&mut self, n: u64) {
        self.dimension += n as i32;
    }
}
impl Halton {
    fn dim(&self) -> f32 {
        let h = hash_dimension(self.hash, self.dimension);
        if self.dimension == 0 {
            fixed_to_float(owen_scramble(self.index.reverse_bits(), low32(h)))
        } else {
            owen_scrambled_radical_inverse(
                PRIME_TABLE[(self.dimension % 1024) as usize],
                self.index,
                h,
            )
        }
    }
}

pub struct Sobol {
    index: u32,
    hash: u64,
    dimension: i32,
}
impl Sampler for Sobol {
    fn pixel(x: u32, y: u32, n: u32, _spp: u16, seed: u64) -> Self
    where
        Self: Sized,
    {
        Self {
            index: n,
            hash: hash3(x as _, y as _, seed),
            dimension: 0,
        }
    }

    #[inline]
    fn next1(&mut self) -> f32 {
        let dim = self.dim();
        self.dimension += 1;
        dim.x
    }

    #[inline]
    fn next2(&mut self) -> Vec2 {
        let dim = self.dim();
        self.dimension += 2;
        dim
    }

    #[inline]
    fn skip(&mut self, n: u64) {
        self.dimension += (n as i32) & !1;
    }
}
impl Sobol {
    fn dim(&self) -> Vec2 {
        let h = hash_dimension(self.hash, self.dimension);
        let i = owen_scramble(self.index as _, low32(h));
        Vec2::new(
            fixed_to_float(owen_scramble(i.reverse_bits(), high32(h))),
            fixed_to_float(owen_scramble(sobol2(i), low32(mix64(h)))),
        )
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_sobol() {
        assert_eq!(
            Sobol::pixel(0, 0, 0, 0, 0).next2(),
            Vec2::new(0.182183221, 0.827739835)
        );
        assert_eq!(
            Sobol::pixel(0, 0, 1, 0, 0).next2(),
            Vec2::new(0.834863305, 0.179580197)
        );
        assert_eq!(
            Sobol::pixel(0, 0, 2, 0, 0).next2(),
            Vec2::new(0.556520045, 0.618239522)
        );
        assert_eq!(
            Sobol::pixel(0, 0, 3, 0, 0).next2(),
            Vec2::new(0.357120842, 0.266228676)
        );
    }
}
